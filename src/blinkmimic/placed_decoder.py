"""Static NoC placement for the two-layer BF16 decoder tail."""

from pathlib import Path

import ttnn


def cores(begin, end):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(begin, 0), ttnn.CoreCoord(end, 9))])


def accessors(*tensors):
    return [arg for tensor in tensors for arg in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]


def kernel(path, workers, args, runtime, config, role=None):
    return ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name(path)), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=workers, compile_time_args=args, runtime_args=runtime, config=config,
        defines=[] if role is None else [(role, "1")],
    )


def prepare_weights(w1, w2, *, consumers):
    """Lay out one projection shard per worker, once per weight update."""
    cached, buffers, loaders = [], [], []
    device = w1.device()
    for source, first, columns, inner, width in ((w1, 0, 8, 16, 8), (w2, 8, consumers, 8, 1)):
        workers = cores(first, first + columns - 1)
        shard = ttnn.ShardSpec(workers, (inner * 32, 32), ttnn.ShardOrientation.ROW_MAJOR)
        memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        tensor = ttnn.empty((1, 1, columns * 10 * inner * 32, 32), device=device,
                            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=memory)
        runtime = ttnn.RuntimeArgs()
        for y in range(10):
            for x in range(columns):
                runtime[first + x][y] = [source.buffer_address(), x if width > 1 else 0]
        cached.append(tensor)
        buffers.append(ttnn.cb_descriptor_from_sharded_tensor(1, tensor))
        loaders.append(kernel("placed_decoder_dataflow.cpp", workers, [inner, width, *accessors(source)],
                              runtime, ttnn.ReaderConfigDescriptor(), "WEIGHT_CACHE"))
    descriptor = ttnn.ProgramDescriptor(kernels=loaders, cbs=buffers, semaphores=[])

    def refresh():
        ttnn.generic_op([w1, w2, *cached], descriptor)

    return cached, buffers, refresh


def make(input_tensor, w1, b1, w2, b2, *, multicast, save_tape=False, consumers=3, cache_weights=False, block=4, stream_input=False, batched_k=False, prefetch=False,
         prepared_weights=None, tape_destination=None):
    """Create one device program and persistent output buffers."""
    cache_weights = cache_weights or prepared_weights is not None
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    if (device.arch() != ttnn.Arch.BLACKHOLE or grid.x < 8 + consumers or grid.y < 10
            or consumers not in (2, 3) or block not in (1, 2, 4)
            or prefetch and not (multicast and stream_input)
            or [tuple(x.shape) for x in (input_tensor, w1, b1, w2, b2)] != [
                (1, 1, 1280, 512), (1, 1, 512, 256), (1, 1, 1, 256),
                (1, 1, 256, 29), (1, 1, 1, 29),
            ]
            or any(x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT
                   or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(x.tile.tile_shape) != (32, 32) or x.tile.transpose_of_faces
                   or x.tile.transpose_within_face for x in (input_tensor, w1, b1, w2, b2))):
        raise ValueError("Unsupported decoder tail placement")

    first, last, all_cores = cores(0, 7), cores(8, 7 + consumers), cores(0, 7 + consumers)
    output = ttnn.empty((1, 1, 1280, 29), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tape = tape_destination
    if tape is not None and (not save_tape or tuple(tape.shape) != (1, 1, 1280, 256)
                             or tape.memory_config() != ttnn.DRAM_MEMORY_CONFIG or tape.dtype != ttnn.bfloat16
                             or tape.layout != ttnn.TILE_LAYOUT):
        raise ValueError("Unsupported decoder tape destination")
    if save_tape and tape is None:
        tape = ttnn.empty((1, 1, 1280, 256), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    fr, fc, fw, sr, sc, sw = (ttnn.RuntimeArgs() for _ in range(6))
    for y in range(10):
        producer_row = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(8)]
        segments = []
        for core in sorted(producer_row[1:], key=lambda c: (c.y, c.x)):
            if segments and segments[-1][2] == core.y and segments[-1][1] + 1 == core.x:
                segments[-1][1] = core.x
            else:
                segments.append([core.x, core.x, core.y])
        row_multicast = [len(segments), *(item for segment in segments for item in segment)]
        routes = []
        for row in range(4):
            dest = device.worker_core_from_logical_core(ttnn.CoreCoord(8 + row % consumers, y))
            routes += [dest.x, dest.y, row // consumers]
        for x in range(8):
            fr[x][y] = [4 * y, x, input_tensor.buffer_address(), w1.buffer_address(), b1.buffer_address(),
                        *row_multicast]
            fc[x][y] = [4]
            fw[x][y] = [4 * y, x, 0 if tape is None else tape.buffer_address(), *routes]
        for x in range(consumers):
            worker = x + 8
            rows = [4 * y + i for i in range(x, 4, consumers)]
            sr[worker][y] = [w2.buffer_address(), b2.buffer_address(), len(rows)]
            sc[worker][y] = [len(rows)]
            sw[worker][y] = [output.buffer_address(), len(rows), *rows]

    dataflow, compute = "placed_decoder_dataflow.cpp", "placed_decoder_compute.cpp"
    if prepared_weights is not None:
        cached_values, weight_buffers, refresh = prepared_weights
    elif cache_weights:
        cached_values, weight_buffers, refresh = prepare_weights(w1, w2, consumers=consumers)
        refresh()
    else:
        cached_values, weight_buffers, refresh = [], [], None

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                       dst_full_sync_en=True)
    kernels = [
        kernel(dataflow, first, [int(multicast), int(cache_weights), int(stream_input), int(prefetch), *accessors(input_tensor, w1, b1)], fr,
               ttnn.ReaderConfigDescriptor(), "FIRST_READER"),
        kernel(compute, first, [0, 16, 1, block, int(batched_k)], fc, cfg),
        kernel(dataflow, first, [int(save_tape), *accessors(output if tape is None else tape)], fw,
               ttnn.WriterConfigDescriptor(), "FIRST_WRITER"),
        kernel(dataflow, last, [int(cache_weights), *accessors(w2, b2)], sr, ttnn.ReaderConfigDescriptor()),
        kernel(compute, last, [5, 8, 0, min(block, 2), int(batched_k)], sc, cfg),
        kernel(dataflow, last, accessors(output), sw, ttnn.WriterConfigDescriptor(), "FINAL_WRITER"),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=2048 * pages, core_ranges=workers,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=ttnn.bfloat16, page_size=2048,
                          )])
        for index, pages, workers in ((0, 64, first), (1, 16, all_cores), (2, 1, all_cores),
                                       (5, 16, all_cores), (16, 4, all_cores))
        if index != 1 or not cache_weights
    ]
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(6 if stream_input else 3)]
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, cbs=[*buffers, *weight_buffers], semaphores=semaphores)
    tensors = [input_tensor, w1, b1, w2, b2, output, *cached_values]
    if tape is not None:
        tensors.append(tape)

    def run():
        ttnn.generic_op(tensors, descriptor)
        return output, tape

    return run, refresh
