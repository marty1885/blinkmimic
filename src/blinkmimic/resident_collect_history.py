"""Advance the packed G1 collector history and reset newly started episodes."""

from pathlib import Path

import ttnn


def advance(observations, history):
    rows, device = history.shape[2], history.device()
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    work = rows // 16
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, work)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    start = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [start, count, history.buffer_address(), observations.buffer_address()]
                    compute[x][y] = [count]
                    writer[x][y] = [start, count, history.buffer_address()]
                    start += count
    assert start == work

    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    root = Path(__file__)
    flow = str(root.with_name("resident_collect_history_dataflow.cpp"))
    math = str(root.with_name("resident_collect_history_compute.cpp"))
    accessor = ttnn.TensorAccessorArgs(history).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=accessor, runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores,
                              runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=accessor, runtime_args=writer, defines=[("HISTORY_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=8192 * pages, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)])
        for index, pages in ((0, 35), (16, 31))
    ]
    ttnn.generic_op([observations, history], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
