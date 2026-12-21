"""Move equal, tile-aligned time slices with one NoC program."""

from pathlib import Path

import ttnn


def supported(value, size, count, dim=2):
    if dim not in (0, 1, 2) or value.shape[dim] != size * count:
        return False
    contiguous = (
        value.shape[2] % 32 == 0 if dim == 0 else
        value.shape[0] == 1 and value.shape[2] % 32 == 0 if dim == 1 else
        value.shape[0] == value.shape[1] == 1 and size % 32 == 0
    )
    return (
        contiguous and 1 < count <= 33 and value.layout == ttnn.TILE_LAYOUT and
        value.dtype in (ttnn.float32, ttnn.bfloat16) and
        value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    )


def execute(value, size, count, dim=2):
    shape = list(value.shape)
    shape[dim] = size
    device = value.device()
    outputs = tuple(ttnn.empty(shape, dtype=value.dtype, layout=ttnn.TILE_LAYOUT,
                               device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for _ in range(count))
    pages = shape[0] * shape[1] * (shape[2] // 32) * ((shape[3] + 31) // 32)
    page_bytes = 4096 if value.dtype == ttnn.float32 else 2048
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, pages * count)
    reader, writer = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    address = value.buffer_address()
    destinations = [output.buffer_address() for output in outputs]
    start = 0
    for group, length in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [start, length, address]
                    writer[x][y] = [start, length, *destinations]
                    start += length

    kernel = str(Path(__file__).with_name("resident_row_split_dataflow.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = [pages, page_bytes, *ttnn.TensorAccessorArgs(value).get_compile_time_args()]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=kernel, source_type=source, core_ranges=cores,
                              compile_time_args=args, runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=kernel, source_type=source, core_ranges=cores,
                              compile_time_args=args, runtime_args=writer, defines=[("ROW_SPLIT_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    buffer = ttnn.CBDescriptor(total_size=16 * page_bytes, core_ranges=cores,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=value.dtype,
                                                                           page_size=page_bytes)])
    ttnn.generic_op([value, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[buffer]))
    return outputs
