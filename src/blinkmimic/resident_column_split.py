"""Column slices issued together from one FP32 tile band."""

import os

import ttnn


def execute(value, ranges, previous=()):
    if (os.environ.get("BLINKMIMIC_NATIVE_COLUMN_SPLIT", "1") != "1" or not 2 <= len(ranges) <= 12
            or value.layout != ttnn.TILE_LAYOUT or value.dtype != ttnn.float32
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or value.shape[0] != 1 or value.shape[1] != 1 or value.shape[2] % 32
            or value.shape[3] > 160 or any(not 0 < width <= 32 for _, width in ranges)
            or all(offset % 32 == 0 for offset, _ in ranges)
            or value.device().arch() != ttnn.Arch.BLACKHOLE):
        return None
    tile = value.tile
    if (tuple(tile.tile_shape) != (32, 32) or tile.transpose_within_face or tile.transpose_of_faces
            or value.padded_shape[2] != value.shape[2]
            or value.padded_shape[3] != (value.shape[3] + 31) // 32 * 32):
        return None
    return project(value, 0, value.padded_shape[3] // 32, ranges, previous=previous)


def project(value, first_tile, slots, ranges, *, previous=()):
    """Project columns from an aligned tile window without materializing the window."""
    from . import resident_heading

    rows = value.shape[2]
    shapes = tuple((1, 1, rows, width) for _, width in ranges)
    carry_mask = sum(1 << i for i, gradient in enumerate(previous) if gradient is not None)
    carries = tuple(gradient for gradient in previous if gradient is not None)
    arguments = (slots, len(ranges), *(v for pair in ranges for v in pair), carry_mask)
    return resident_heading.run_tiles(
        (value, *carries), len(ranges), "resident_column_split_compute.cpp", arguments,
        full_dest=True, split_rows=True, output_shapes=shapes, work_pages=rows // 32,
        dataflow_kernel="resident_column_split_dataflow.cpp", io_pages=(slots + len(carries), len(ranges)),
        dataflow_args=(slots, value.padded_shape[3] // 32, first_tile, len(carries)),
    )


def narrow(value, start, end):
    """Read only the tile band that overlaps a narrow column slice."""
    if (os.environ.get("BLINKMIMIC_NATIVE_NARROW_COLUMNS", "1") != "1"
            or len(value.shape) != 4 or not 0 <= start < end <= value.shape[3]
            or end - start > 32 or start % 32 == 0 and end % 32 == 0
            or tuple(value.shape)[:2] != (1, 1)
            or value.shape[2] < 1024 or value.shape[2] % 32
            or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or value.device().arch() != ttnn.Arch.BLACKHOLE):
        return None
    tile = value.tile
    if (tuple(tile.tile_shape) != (32, 32) or tile.transpose_within_face or tile.transpose_of_faces
            or value.padded_shape[2] != value.shape[2]
            or value.padded_shape[3] != (value.shape[3] + 31) // 32 * 32):
        return None
    first_tile = start // 32
    slots = (end - 1) // 32 - first_tile + 1
    return project(value, first_tile, slots, ((start % 32, end - start),))[0]
