"""Blackhole SiLU adjoint specialized for normalized BF16 activations."""

import os

import ttnn

from . import resident_heading


def execute(grad, activation, destination=None):
    if os.environ.get("BLINKMIMIC_FAST_SILU_ADJOINT") != "1":
        return None
    if (grad.device().arch() != ttnn.Arch.BLACKHOLE
            or grad.shape != activation.shape or grad.padded_shape != activation.padded_shape
            or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
                   or tuple(t.tile.tile_shape) != (32, 32) or t.tile.transpose_within_face
                   or t.tile.transpose_of_faces for t in (grad, activation))):
        return None
    return resident_heading.run_tiles(
        (activation, grad), 1, "resident_silu_adjoint_compute.cpp",
        dataflow_kernel="resident_silu_adjoint_dataflow.cpp",
        io_pages=(16, 8), dtype=ttnn.bfloat16,
        tail_outputs=(destination,) if destination is not None else (),
        l1_outputs=int(destination is not None and destination.memory_config() == ttnn.L1_MEMORY_CONFIG),
        dataflow_accessors=(activation, grad),
    )[0]
