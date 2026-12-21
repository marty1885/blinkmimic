"""Copy a tiled row band, with zero fill for its adjoint."""

import os
from pathlib import Path

import ttnn


def execute(value, source_row, target_row, rows, output_rows):
    if (os.environ.get("BLINKMIMIC_DIRECT_ROW_SLICE", "1") != "1"
            or len(value.shape) != 4 or min(rows, output_rows) <= 0
            or not 0 <= source_row <= value.shape[2] - rows
            or not 0 <= target_row <= output_rows - rows
            or value.layout != ttnn.TILE_LAYOUT
            or value.dtype not in (ttnn.bfloat16, ttnn.float32)
            or (value.dtype == ttnn.bfloat16 and (source_row - target_row) % 2)
            or value.device().arch() != ttnn.Arch.BLACKHOLE
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        return None
    batch, groups, input_rows, cols = value.shape
    col_tiles = (cols + 31) // 32
    source_tiles = (input_rows + 31) // 32
    output_tiles = (output_rows + 31) // 32
    tile = value.tile
    if (tuple(value.padded_shape) != (batch, groups, source_tiles * 32, col_tiles * 32)
            or tuple(tile.tile_shape) != (32, 32) or tile.transpose_of_faces or tile.transpose_within_face):
        return None
    work = batch * groups * output_tiles * col_tiles
    if work < 16:
        return None
    device = value.device()
    page_bytes = 4096 if value.dtype == ttnn.float32 else 2048
    output = ttnn.empty((batch, groups, output_rows, cols), dtype=value.dtype,
                        layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, work)
    reader, writer = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    begin = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [begin, count, value.buffer_address()]
                    writer[x][y] = [begin, count, output.buffer_address()]
                    begin += count
    assert begin == work
    args = [page_bytes, col_tiles, source_tiles, output_tiles, source_row, target_row, rows,
            *ttnn.TensorAccessorArgs(value).get_compile_time_args()]
    kernel = str(Path(__file__).with_name("resident_row_slice_dataflow.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    kernels = [
        ttnn.KernelDescriptor(kernel_source=kernel, source_type=source, core_ranges=cores,
                              compile_time_args=args, runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=kernel, source_type=source, core_ranges=cores,
                              compile_time_args=args, runtime_args=writer, defines=[("ROW_SLICE_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    buffer = ttnn.CBDescriptor(total_size=16 * page_bytes, core_ranges=cores,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=value.dtype,
                                                                           page_size=page_bytes)])
    ttnn.generic_op([value, output], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[buffer]))
    return output
