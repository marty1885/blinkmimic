"""Read packed tracking errors directly in the critic's body-major feature order."""

from pathlib import Path

import ttnn


def supported(fields):
    value = fields[0]
    return (value.device().arch() == ttnn.Arch.BLACKHOLE
            and value.shape[0] == 1 and value.shape[2] % 32 == 0 and value.shape[3] == 32
            and all(field.shape == value.shape and field.dtype == ttnn.float32
                    and field.layout == ttnn.TILE_LAYOUT
                    and field.memory_config() == ttnn.DRAM_MEMORY_CONFIG for field in fields))


def pack(fields):
    value = fields[0]
    bodies, rows = value.shape[1], value.shape[2] * 32
    assert rows % 1024 == 0 and value.shape[3] == 32
    device = value.device()
    blocks = rows // 1024
    width = (3 * bodies + 31) // 32
    output = ttnn.empty((1, 1, rows, 3 * bodies), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    work = blocks * width
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, work)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    addresses = [field.buffer_address() for field in fields]
    offset = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [offset, count, *addresses]
                    compute[x][y] = [count]
                    writer[x][y] = [offset, count, output.buffer_address()]
                    offset += count
    assert offset == work
    flow = str(Path(__file__).with_name("resident_critic_body_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_reference_body_compute.cpp"))
    file_path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=file_path, core_ranges=cores,
                              compile_time_args=[bodies, blocks, *ttnn.TensorAccessorArgs(value).get_compile_time_args()],
                              runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=file_path, core_ranges=cores,
                              compile_time_args=[], runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=file_path, core_ranges=cores,
                              compile_time_args=[bodies, blocks, *ttnn.TensorAccessorArgs(output).get_compile_time_args()],
                              runtime_args=writer, defines=[("CRITIC_BODY_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=4096 * count, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=ttnn.float32, page_size=4096)])
        for index, count in ((0, 16), (16, 16), (24, 32))
    ]
    ttnn.generic_op([*fields, output], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return output
