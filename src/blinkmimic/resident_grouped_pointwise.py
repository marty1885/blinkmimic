"""Batch gradients and scalar optimizer operations into one tiled dispatch."""

from itertools import accumulate
from math import prod
from pathlib import Path
import struct

import ttnn


def supported(value, dtype):
    return (value.dtype == dtype and value.layout == ttnn.TILE_LAYOUT
            and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and tuple(value.tile.tile_shape) == (32, 32)
            and not value.tile.transpose_within_face and not value.tile.transpose_of_faces)


def launch(entries, *, scale=None, clip=0.0):
    """Add per-tensor contributions or scale a group in its original dtype."""
    first = entries[0][0]
    dtype, device = first.dtype, first.device()
    scale_mode = scale is not None
    page_bytes = 2048 if dtype == ttnn.bfloat16 else 4096
    outputs = [
        ttnn.empty(values[0].shape, dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)
        for values in entries
    ]
    offsets = tuple(accumulate((prod(values[0].padded_shape) // 1024 for values in entries), initial=0))
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, offsets[-1])
    runtime_args = []
    clip_bits, = struct.unpack("<I", struct.pack("<f", clip))
    scale_address = scale.buffer_address() if scale_mode else 0
    entry = 0
    cursor = 0
    for core_group, count in ((large, high), (small, low)):
        for rect in core_group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    read, write, math = [], [], []
                    stop = cursor + count
                    while cursor < stop:
                        values = entries[entry]
                        start = cursor - offsets[entry]
                        tiles = min(stop, offsets[entry + 1]) - cursor
                        read.extend((start, tiles, len(values), *(t.buffer_address() for t in values)))
                        write.extend((start, tiles, outputs[entry].buffer_address()))
                        math.extend((tiles, len(values)))
                        cursor += tiles
                        if cursor == offsets[entry + 1]:
                            entry += 1
                    segments = len(math) // 2
                    runtime_args.append((x, y, ([segments, scale_address, *read],
                                               [segments, clip_bits, *math], [segments, *write])))
    assert cursor == offsets[-1]

    # TTNN caches the compiled layout of runtime args for each core.
    lengths = tuple(max(len(args[i]) for _, _, args in runtime_args) for i in range(3))
    readers, computes, writers = descriptors = tuple(ttnn.RuntimeArgs() for _ in range(3))
    for x, y, args in runtime_args:
        for descriptor, words, length in zip(descriptors, args, lengths, strict=True):
            descriptor[x][y] = words + [0] * (length - len(words))

    flow = str(Path(__file__).with_name("resident_grouped_pointwise_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_grouped_pointwise_compute.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = [page_bytes, int(scale_mode), int(clip > 0)]
    accessor = ttnn.TensorAccessorArgs(first).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=[*args, *accessor, lengths[0]], runtime_args=readers,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores,
                              compile_time_args=[*args, lengths[1]], runtime_args=computes, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=[*args, *accessor, lengths[2]], runtime_args=writers,
                              defines=[("POINTWISE_WRITER", "1")], config=ttnn.WriterConfigDescriptor()),
    ]
    formats = [(0, 16, page_bytes, dtype), (16, 8, page_bytes, dtype)]
    if scale_mode:
        formats.extend(((1, 1, 4096, ttnn.float32), (8, 1, 4096, ttnn.float32)))
    buffers = [
        ttnn.CBDescriptor(total_size=tiles * size, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt,
                                                                     page_size=size)])
        for index, tiles, size, fmt in formats
    ]
    tensors = [tensor for values in entries for tensor in values]
    if scale_mode:
        tensors.append(scale)
    ttnn.generic_op([*tensors, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return outputs


def scale_gradients(gradients, scale, clip):
    if (scale.device().arch() != ttnn.Arch.BLACKHOLE or not supported(scale, ttnn.float32)
            or tuple(scale.shape) != (1, 1, 1, 1)
            or any(g.dtype not in (ttnn.float32, ttnn.bfloat16) or not supported(g, g.dtype)
                   for _, g in gradients)):
        return False
    for dtype in (ttnn.float32, ttnn.bfloat16):
        group = [(p, g) for p, g in gradients if g.dtype == dtype]
        if group:
            values = launch([(g,) for _, g in group], scale=scale, clip=clip)
            for (p, _), grad in zip(group, values, strict=True):
                p.set_grad(grad)
    return True


def accumulate_pending(entries):
    """Flush ready gradients in batches while preserving each addition order."""
    outputs = [None] * len(entries)
    grouped, indices = [], []
    for i, entry in enumerate(entries):
        first = entry[0]
        if (first.device().arch() == ttnn.Arch.BLACKHOLE
                and all(supported(t, ttnn.float32) and t.padded_shape == first.padded_shape for t in entry)):
            grouped.append(entry)
            indices.append(i)
        else:
            value = first
            for term in entry[1:]:
                value = ttnn.add(value, term)
            outputs[i] = value
    if grouped:
        if len(grouped) > 1 or len(grouped[0]) > 2:
            for i, value in zip(indices, launch(grouped), strict=True):
                outputs[i] = value
        else:
            i, = indices
            pair, = grouped
            outputs[i] = ttnn.add(*pair)
    return outputs
