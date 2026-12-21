"""Fused FP32 replay packing for the G1 transition layout."""

from pathlib import Path

import ttnn


def constants(center, scale):
    repeats = ttnn.Shape((1, 1, 32, 1))
    return ttnn.repeat(center, repeats), ttnn.repeat(ttnn.reciprocal(scale), repeats)


def pack(data, center, inverse, replay):
    rows = data.shape[2]
    device = data.device()
    outputs = tuple(ttnn.empty((1, 1, rows, width), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for width in (33, 76, 76, 29))
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    work = rows // 16
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, work)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    sources = [t.buffer_address() for t in (data, center, inverse)]
    destinations = [t.buffer_address() for t in (*outputs, replay)]
    start = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [start, count, *sources]
                    compute[x][y] = [count]
                    writer[x][y] = [start, count, *destinations]
                    start += count
    assert start == work

    flow = str(Path(__file__).with_name("resident_ingress_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_ingress_compute.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    accessor = ttnn.TensorAccessorArgs(data).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=accessor, runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores,
                              runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=accessor, runtime_args=writer, defines=[("INGRESS_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=4096 * pages, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=slot, data_format=ttnn.float32, page_size=4096)])
        for slot, pages in ((0, 16), (1, 4), (8, 2), (16, 36))
    ]
    ttnn.generic_op([data, center, inverse, *outputs, replay],
                    ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return outputs
