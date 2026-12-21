"""Reduce the optimizer's gradient norm without materializing squared gradients."""

from itertools import accumulate
from pathlib import Path

import ttnn


def sum_squares(gradients):
    if not gradients:
        return None
    device = gradients[0].device()
    if (device.arch() != ttnn.Arch.BLACKHOLE
            or any(g.dtype not in (ttnn.float32, ttnn.bfloat16) or g.layout != ttnn.TILE_LAYOUT
                   or g.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or g.shape[0] != 1 or g.shape[1] != 1
                   or tuple(g.tile.tile_shape) != (32, 32)
                   or g.tile.transpose_within_face or g.tile.transpose_of_faces for g in gradients)):
        return None
    mixed = any(g.dtype == ttnn.bfloat16 for g in gradients)
    sizes = tuple((g.padded_shape[2] // 32, g.padded_shape[3] // 32) for g in gradients)
    ranges = [0, *accumulate(h * w for h, w in sizes)]
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    workers, cores, large, small, high, low = ttnn.split_work_to_cores(available, ranges[-1])
    partials = ttnn.empty((1, workers, 32, 32), device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    reader, writer, compute = (ttnn.RuntimeArgs() for _ in range(3))
    start = index = worker = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    end = start + count
                    load = []
                    reduce = []
                    while start < end:
                        grad = gradients[index]
                        h, w = sizes[index]
                        stop = min(ranges[index + 1], end)
                        offset = start - ranges[index]
                        length = stop - start
                        narrow = int(grad.dtype == ttnn.bfloat16)
                        load.extend((grad.buffer_address(), offset, length, narrow))
                        reduce.extend((offset, length, w, h,
                                       grad.shape[2] - 32 * (h - 1), grad.shape[3] - 32 * (w - 1), narrow))
                        start = stop
                        if start == ranges[index + 1]:
                            index += 1
                    reader[x][y] = [len(load) // 4, *load]
                    compute[x][y] = [len(load) // 4, *reduce]
                    writer[x][y] = [partials.buffer_address(), worker]
                    worker += 1
    assert start == ranges[-1]
    assert worker == workers
    flow = str(Path(__file__).with_name("resident_gradient_norm_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_gradient_norm_compute.cpp"))
    path_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = ttnn.TensorAccessorArgs(gradients[0]).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=path_type, core_ranges=cores,
                              compile_time_args=[int(mixed), *args], runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=path_type, core_ranges=cores,
                              compile_time_args=[int(mixed)], runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=path_type, core_ranges=cores,
                              compile_time_args=[int(mixed), *args], runtime_args=writer, defines=[("NORM_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    formats = [(0, 16, 4096, ttnn.float32), (16, 1, 4096, ttnn.float32)]
    if mixed:
        formats.append((2, 16, 2048, ttnn.bfloat16))
    buffers = [
        ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=dtype, page_size=size)])
        for index, pages, size, dtype in formats
    ]
    ttnn.generic_op([*gradients, partials], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return ttnn.sum(partials, dim=[1, 2, 3], keepdim=True)
