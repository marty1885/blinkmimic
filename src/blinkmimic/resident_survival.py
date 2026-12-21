"""Fused FP32 termination probability and its state adjoint."""

import os
import struct

import ttnn

from . import resident_heading
from . import resident_ops as d


def survival(position, rotation_zz, ref_position, ref_rotation_zz, height, tilt):
    if (os.environ.get("BLINKMIMIC_FUSED_SURVIVAL", "1") != "1"
            or ref_position.get_requires_grad() or ref_rotation_zz.get_requires_grad()):
        return None
    tensors = (position, rotation_zz, ref_position, ref_rotation_zz)
    inputs = tuple(map(d.raw, tensors))
    rows = inputs[0].shape[2]
    if (rows < 1024 or rows % 32
            or inputs[0].device().arch() != ttnn.Arch.BLACKHOLE
            or any(tuple(value.shape) != (1, 1, rows, width)
                   or tuple(value.padded_shape) != (1, 1, rows, 32)
                   or value.layout != ttnn.TILE_LAYOUT or value.dtype != ttnn.float32
                   or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(value.tile.tile_shape) != (32, 32)
                   or value.tile.transpose_of_faces or value.tile.transpose_within_face
                   for value, width in zip(inputs, (3, 1, 3, 1), strict=True))):
        return None

    thresholds = struct.unpack("<II", struct.pack("<ff", height, tilt))
    scalar_shape = inputs[1].shape
    probability, tape = resident_heading.run_tiles(
        inputs, 2, "resident_survival_compute.cpp", (0, *thresholds), full_dest=True,
        split_faces=True, output_shapes=(scalar_shape, (1, 1, rows, 4)),
    )

    def backward(grad, _result, values, active):
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        if grad.dtype != ttnn.float32:
            grad = ttnn.typecast(grad, ttnn.float32)
        dp, dr = resident_heading.run_tiles(
            (tape, grad), 2, "resident_survival_compute.cpp", (1, *thresholds),
            split_faces=True, output_shapes=(values[0].shape, scalar_shape),
        )
        return dp if active[0] else None, dr if active[1] else None, None, None

    return d.op(lambda *_: probability, backward, *tensors)
