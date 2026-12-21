"""Transpose batch lanes and field planes directly between tiled tensors."""

import os

import ttnn


def execute(value, *, unpack):
    if (os.environ.get("BLINKMIMIC_NATIVE_PACKED_FIELDS", "1") != "1"
            or len(value.shape) != 4
            or value.dtype != ttnn.float32
            or value.layout != ttnn.TILE_LAYOUT
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or value.device().arch() != ttnn.Arch.BLACKHOLE):
        return None
    tile = value.tile
    if (tuple(tile.tile_shape) != (32, 32) or tile.transpose_within_face or tile.transpose_of_faces):
        return None
    if unpack:
        fields, groups, row_tiles, width = value.shape
        if width != 32:
            return None
    else:
        batches, groups, rows, fields = value.shape
        if batches != 1 or rows % 32:
            return None
        row_tiles = rows // 32
    if not 0 < fields <= 32 or row_tiles <= 0 or row_tiles % 32:
        return None
    expanded = (1, groups, row_tiles * 32, fields)
    packed = (fields, groups, row_tiles, 32)
    expected_padding = packed if unpack else (*expanded[:3], 32)
    if tuple(value.padded_shape) != expected_padding:
        return None

    from . import resident_heading

    output = expanded if unpack else packed
    return resident_heading.run_tiles(
        (value,), 1, "resident_packed_fields_compute.cpp", output_shapes=(output,),
        work_pages=groups * row_tiles, dataflow_kernel="resident_packed_fields_dataflow.cpp",
        dataflow_args=(groups, row_tiles, fields, int(unpack)),
    )[0]
