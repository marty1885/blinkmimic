"""Fused square of the clipped geodesic angle and its trace adjoint."""

import os

import ttnn

from . import resident_heading
from . import resident_ops as d


def squared(trace):
    if os.environ.get("BLINKMIMIC_FUSED_ANGLE_LOSS", "1") != "1":
        return None
    value = d.raw(trace)
    if (len(value.shape) != 4 or value.device().arch() != ttnn.Arch.BLACKHOLE
            or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or tuple(value.tile.tile_shape) != (32, 32)
            or value.tile.transpose_within_face or value.tile.transpose_of_faces):
        return None
    faces = value.shape[3] == 1
    if faces:
        if tuple(value.shape)[:2] != (1, 1) or value.shape[2] % 32:
            return None
    elif value.shape[3] % 32:
        return None

    def forward(x):
        return resident_heading.run_tiles(
            (x,), 1, "resident_angle_loss_compute.cpp", (0, int(faces)),
            split_faces=faces,
        )[0]

    def backward(grad, _result, inputs, _active):
        if grad.dtype != ttnn.float32:
            grad = ttnn.typecast(grad, ttnn.float32)
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        return resident_heading.run_tiles(
            (inputs[0], grad), 1, "resident_angle_loss_compute.cpp", (1, int(faces)),
            split_faces=faces,
        )

    return d.op(forward, backward, trace)
