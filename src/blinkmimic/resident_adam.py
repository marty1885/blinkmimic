"""Read and update all supported Adam parameter tiles in a single device program."""

from itertools import accumulate, chain
from math import prod
from pathlib import Path
import os
import struct

import ttnn


def supported(entry):
    weight = entry[0]
    if weight.device().arch() != ttnn.Arch.BLACKHOLE:
        return False
    allowed_gradient = (ttnn.float32, ttnn.bfloat16) if os.environ.get("BLINKMIMIC_ADAM_DIRECT_BF16", "1") == "1" else (ttnn.float32,)
    return (entry[1].dtype in allowed_gradient
            and all(t.shape == weight.shape and t.padded_shape == weight.padded_shape
                    and (i == 1 or t.dtype == ttnn.float32) and t.layout == ttnn.TILE_LAYOUT
                    and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                    and tuple(t.tile.tile_shape) == (32, 32)
                    and not t.tile.transpose_within_face and not t.tile.transpose_of_faces
                    for i, t in enumerate(entry)))


def step(entries, rate, eps, beta1, beta2, *, scale=None):
    device = rate.device()
    scalars = (rate, eps) if scale is None else (rate, eps, scale)
    mixed = any(g.dtype == ttnn.bfloat16 for _, g, _, _ in entries)
    constants_on_device = tuple(ttnn.repeat(t, ttnn.Shape((1, 1, 32, 32))) for t in scalars)
    ranges = [0, *accumulate(prod(w.padded_shape) // 1024 for w, *_ in entries)]
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, ranges[-1])
    flow, compute = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    constants = list(struct.unpack("<IIII", struct.pack("<ffff", beta1, beta2, 1 - beta1, 1 - beta2)))
    start, index = 0, 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    end = start + count
                    segments = []
                    math_segments = []
                    while start < end:
                        stop = min(end, ranges[index + 1])
                        narrow = int(entries[index][1].dtype == ttnn.bfloat16)
                        length = stop - start
                        segments.extend((start - ranges[index], length,
                                         *(value.buffer_address() for value in entries[index]), narrow))
                        math_segments.extend((length, narrow))
                        start = stop
                        if start == ranges[index + 1]:
                            index += 1
                    flow[x][y] = [len(segments) // 7, *(t.buffer_address() for t in constants_on_device), *segments]
                    compute[x][y] = [len(math_segments) // 2, *constants, *math_segments]
    assert start == ranges[-1]
    file_path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    dataflow = str(Path(__file__).with_name("resident_adam_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_adam_compute.cpp"))
    scalar_count = len(constants_on_device)
    accessor = ttnn.TensorAccessorArgs(entries[0][0]).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=file_path, core_ranges=cores,
                              compile_time_args=[scalar_count, int(mixed), *accessor], runtime_args=flow, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=file_path, core_ranges=cores,
                              compile_time_args=[scalar_count, int(mixed)], runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=file_path, core_ranges=cores,
                              compile_time_args=[scalar_count, int(mixed), *accessor], runtime_args=flow, defines=[("ADAM_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    formats = [(0, 8, 4096, ttnn.float32), (1, scalar_count, 4096, ttnn.float32), (16, 6, 4096, ttnn.float32)]
    if mixed:
        formats.append((2, 2, 2048, ttnn.bfloat16))
    buffers = [
        ttnn.CBDescriptor(total_size=size * pages, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=dtype, page_size=size)])
        for index, pages, size, dtype in formats
    ]
    ttnn.generic_op([*chain.from_iterable(entries), *constants_on_device],
                    ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
