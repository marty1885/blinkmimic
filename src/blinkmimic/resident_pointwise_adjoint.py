"""Fused adjoints for pointwise expressions with a reused intermediate."""

import ttnn

from . import resident_heading
from . import resident_ops as d


def sigmoid_adjoint(gradient, activation, target):
    if (gradient.device().arch() != ttnn.Arch.BLACKHOLE
            or any(value.shape != gradient.shape or value.padded_shape != gradient.padded_shape
                   or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
                   or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(value.tile.tile_shape) != (32, 32)
                   or value.tile.transpose_of_faces or value.tile.transpose_within_face
                   for value in (gradient, activation))):
        return None, False
    previous, = d.previous_adjoints((target,), (0,), gradient)
    accumulated = previous is not None
    operands = (gradient, activation, previous) if accumulated else (gradient, activation)
    result, = resident_heading.run_tiles(
        operands, 1, "resident_pointwise_adjoint.cpp", (int(accumulated),),
    )
    return result, accumulated
