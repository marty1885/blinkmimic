"""Read aligned reference channels directly into the packed reward layout."""

from pathlib import Path

import ttnn


def pack(value, start, bodies):
    rows = value.shape[2]
    assert rows % 1024 == 0 and start % 32 == 0
    assert value.dtype == ttnn.float32 and value.layout == ttnn.TILE_LAYOUT
    assert value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    device = value.device()
    blocks = rows // 1024
    channels = bodies * 18
    channel_tiles = (channels + 31) // 32
    result = ttnn.empty((18, bodies, rows // 32, 32), dtype=value.dtype,
                        layout=value.layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    work = blocks * channel_tiles
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, work)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    offset = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [offset, count, value.buffer_address()]
                    compute[x][y] = [count]
                    writer[x][y] = [offset, count, result.buffer_address()]
                    offset += count
    assert offset == work
    layout = [value.padded_shape[3] // 32, start // 32, channel_tiles, channels, blocks]
    flow = str(Path(__file__).with_name("resident_reference_body_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_reference_body_compute.cpp"))
    file_path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=file_path, core_ranges=cores,
                              compile_time_args=layout + ttnn.TensorAccessorArgs(value).get_compile_time_args(),
                              runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=file_path, core_ranges=cores,
                              compile_time_args=[], runtime_args=compute,
                              config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=file_path, core_ranges=cores,
                              compile_time_args=layout + ttnn.TensorAccessorArgs(result).get_compile_time_args(),
                              runtime_args=writer, defines=[("REFERENCE_BODY_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    sizes = ((0, 16), (16, 16), (24, 32))
    buffers = [
        ttnn.CBDescriptor(total_size=4096 * size, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=ttnn.float32, page_size=4096)])
        for index, size in sizes
    ]
    ttnn.generic_op([value, result], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return result
