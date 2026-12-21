"""Compute packed body squared norms and their component adjoints in one pass."""

import ttnn

from . import resident_heading, resident_ops as d


def squared_norm(fields, reference=()):
    if len(fields) not in (2, 3):
        return None
    if reference and (len(reference) != len(fields) or any(x.get_requires_grad() for x in reference)):
        return None
    raw = d.raw(fields[0])
    if (raw.device().arch() != ttnn.Arch.BLACKHOLE or raw.shape[3] != 32
            or raw.shape[2] < 32 or raw.shape[2] % 32):
        return None
    for field in (*fields, *reference):
        value = d.raw(field)
        if (value.shape != raw.shape or value.padded_shape != raw.padded_shape or value.dtype != ttnn.float32
                or value.layout != ttnn.TILE_LAYOUT or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or tuple(value.tile.tile_shape) != (32, 32) or value.tile.transpose_within_face
                or value.tile.transpose_of_faces):
            return None
    axes = len(fields)
    differ = int(bool(reference))

    def forward(*values):
        return resident_heading.run_tiles(values, 1, "resident_body_norm.cpp", (0, differ, axes), full_dest=True)[0]

    def backward(grad, _output, values, active):
        grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG) if grad.memory_config() != raw.memory_config() else grad
        if grad.dtype != ttnn.float32:
            grad = ttnn.typecast(grad, ttnn.float32)
        result = resident_heading.run_tiles((*values, grad), axes, "resident_body_norm.cpp", (1, differ, axes), full_dest=True)
        parts = tuple(g if required else None for g, required in zip(result, active[:axes], strict=True))
        return parts + (None,) * len(reference)

    return d.op(forward, backward, *fields, *reference)
