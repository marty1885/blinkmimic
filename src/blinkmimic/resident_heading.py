"""Fused device heading normalization and its FP32 input adjoint."""

from pathlib import Path

import ttml
import ttnn

from . import resident_ops as d


def supported(x, y):
    a, b = d.raw(x), d.raw(y)
    return a.shape == b.shape and all(
        t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and
        t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in (a, b)
    )


def run_tiles(values, output_count, kernel, compile_args=(), l1_outputs=0, scratch=(), *, full_dest=False, split_faces=False, core_data=(), output_shapes=None, split_rows=False, tail_outputs=(), dataflow_kernel="resident_heading_dataflow.cpp",
              work_pages=None, io_pages=None, dataflow_args=(), dtype=ttnn.float32, compute_defines=(), compact_inputs=(), compact_outputs=(), output_dtypes=None, auxiliary_buffers=(), dataflow_accessors=(), unpack_sfpu=False):
    shape = values[0].shape
    device = values[0].device()
    tile_bytes = 2048 if dtype == ttnn.bfloat16 else 4096
    shapes = (shape,) * output_count if output_shapes is None else output_shapes
    compact = bool(compact_inputs or compact_outputs)
    if compact:
        assert split_faces and not split_rows and not dataflow_args and not l1_outputs
        assert dataflow_kernel == "resident_heading_dataflow.cpp" and dtype == ttnn.float32
        assert tuple(shape)[:2] == (1, 1) and shape[2] % 32 == 0 and shape[3] == 1
    if compact_outputs:
        # A page holds the useful faces of two width-one tiles.
        tape_shape = (1, 1, ((shape[2] + 63) // 64) * 32, 32)
        shapes = tuple(tape_shape if i in compact_outputs else size for i, size in enumerate(shapes))
    formats = (dtype,) * output_count if output_dtypes is None else output_dtypes
    provided = (None,) * (output_count - len(tail_outputs)) + tail_outputs
    outputs = tuple(
        output if output is not None else ttnn.empty(
            size, dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG if i < l1_outputs else ttnn.DRAM_MEMORY_CONFIG,
        )
        for i, (size, output, output_dtype) in enumerate(zip(shapes, provided, formats, strict=True))
    )
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    pages = shape[0] * shape[1] * ((shape[2] + 31) // 32) * ((shape[3] + 31) // 32)
    # Two workers own disjoint sixteen-environment faces of each scalar tile.
    work = (pages if work_pages is None else work_pages) * (2 if split_faces or split_rows else 1)
    _, cores, large, small, high, low = ttnn.split_work_to_cores(cores, work)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    addresses = [value.buffer_address() for value in values]
    targets = [value.buffer_address() for value in outputs]
    start = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [start, count, *addresses]
                    compute[x][y] = [count, start, *core_data] if core_data else [count]
                    writer[x][y] = [start, count, *targets]
                    start += count
    assert start == work
    dataflow = str(Path(__file__).with_name(dataflow_kernel))
    math = str(Path(__file__).with_name(kernel))
    fp32 = dtype == ttnn.float32
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32, dst_full_sync_en=full_dest)
    if fp32 or unpack_sfpu:
        config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    accessor = [v for tensor in (dataflow_accessors or (values[0],))
                for v in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]
    l1_accessor = ttnn.TensorAccessorArgs(outputs[0] if l1_outputs else values[0]).get_compile_time_args()
    face_defines = [("SCALAR_FACE_SHARDS", "1")] if split_faces else []
    if split_rows:
        face_defines.append(("ROW_HALF_SHARDS", "1"))
    if dtype == ttnn.bfloat16:
        face_defines.append(("BF16_TILES", "1"))
    def face_range(indices):
        if not compact:
            return []
        if not indices:
            return [0, 0]
        first, end = indices[0], indices[-1] + 1
        assert tuple(indices) == tuple(range(first, end))
        return [first, end]

    if compact:
        face_defines.append(("COMPACT_SCALAR_FACES", "1"))
    kernels = [
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=source, core_ranges=cores,
                              compile_time_args=[len(values), *face_range(compact_inputs), *dataflow_args, *accessor], runtime_args=reader, defines=face_defines,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores,
                              compile_time_args=list(compile_args), runtime_args=compute, config=config,
                              defines=list(compute_defines)),
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=source, core_ranges=cores,
                              compile_time_args=[output_count, l1_outputs, *face_range(compact_outputs), *dataflow_args, *accessor, *l1_accessor], runtime_args=writer, defines=[("HEADING_WRITER", "1"), *face_defines],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    input_pages, output_pages = (len(values), output_count) if io_pages is None else io_pages
    buffers = [
        ttnn.CBDescriptor(total_size=tile_bytes * count * 2, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                     page_size=tile_bytes)])
        for index, count in ((0, input_pages), (16, output_pages), *scratch)
    ]
    for index, count, buffer_dtype in auxiliary_buffers:
        size = 2048 if buffer_dtype == ttnn.bfloat16 else 4096
        buffers.append(ttnn.CBDescriptor(
            total_size=2 * size * count, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=buffer_dtype, page_size=size)],
        ))
    ttnn.generic_op([*values, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return outputs


def execute(values):
    return run_tiles(values, 2, "resident_heading_compute.cpp", (int(len(values) == 4),))


def normalize(x, y):
    original = (d.raw(x), d.raw(y))
    values = execute(original)
    ctx = d.context()
    if not (x.get_requires_grad() or y.get_requires_grad()) or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return tuple(map(d.leaf, values))
    outputs = tuple(ttml.autograd.create_tensor(value) for value in values)

    def backward():
        incoming = tuple(
            output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
            for output, value in zip(outputs, values, strict=True)
        )
        if any(g.memory_config() != ttnn.DRAM_MEMORY_CONFIG for g in incoming):
            incoming = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG) for g in incoming)
        for tensor, grad in zip((x, y), execute((*original, *incoming)), strict=True):
            if tensor.get_requires_grad():
                tensor.add_grad(grad)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links((x, y)))
    for output in outputs:
        output.set_node(node)
    return outputs
