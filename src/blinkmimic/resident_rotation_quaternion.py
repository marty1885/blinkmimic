"""Convert rotation planes to quaternions using only the dominant branch."""

import os

import ttml
import ttnn

from . import resident_heading, resident_ops as d


def convert(fields):
    if os.environ.get("BLINKMIMIC_FUSED_ROTATION_QUATERNION", "0") != "1":
        return None
    raw = tuple(map(d.raw, fields))
    first = raw[0]
    if (first.device().arch() != ttnn.Arch.BLACKHOLE or first.shape[3] not in (1, 32)
            or any(t.shape != first.shape or t.padded_shape != first.padded_shape
                   or t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(t.tile.tile_shape) != (32, 32)
                   or t.tile.transpose_of_faces or t.tile.transpose_within_face for t in raw)):
        return None
    faces = first.shape[3] == 1
    kernel = "resident_rotation_quaternion_compute.cpp"
    context = d.context()
    tape = resident_heading.run_tiles(raw, 6, kernel, (0, int(faces)), full_dest=True, split_faces=faces)
    if (context.get_gradient_mode() != ttml.autograd.GradMode.ENABLED
            or not any(field.get_requires_grad() for field in fields)):
        return tuple(map(d.leaf, tape[:4]))
    result = tuple(map(ttml.autograd.create_tensor, tape[:4]))

    def backward():
        gradients = []
        for value, output in zip(tape, result):
            grad = output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
            if grad.dtype != ttnn.float32:
                grad = ttnn.typecast(grad, ttnn.float32)
            if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
            gradients.append(grad)
        adjoints = resident_heading.run_tiles(
            (*tape, *gradients), 9, kernel, (1, int(faces)), full_dest=True, split_faces=faces,
        )
        d.add_adjoints(fields, adjoints)

    node = context.add_backward_node(backward, ttml.autograd.get_links(fields))
    for output in result:
        output.set_node(node)
    return result


def log(fields):
    raw = tuple(map(d.raw, fields))
    faces = raw[0].shape[3] == 1
    kernel = "resident_quaternion_log_compute.cpp"
    context = d.context()
    values = resident_heading.run_tiles(raw, 4, kernel, (0, int(faces)), full_dest=True, split_faces=faces)
    if (context.get_gradient_mode() != ttml.autograd.GradMode.ENABLED
            or not any(field.get_requires_grad() for field in fields)):
        return tuple(map(d.leaf, values[:3]))
    result = tuple(map(ttml.autograd.create_tensor, values[:3]))

    def backward():
        gradients = []
        for value, output in zip(values, result):
            grad = output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
            if grad.dtype != ttnn.float32:
                grad = ttnn.typecast(grad, ttnn.float32)
            if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
            gradients.append(grad)
        adjoints = resident_heading.run_tiles(
            (*raw, *gradients, values[3]), 4, kernel, (1, int(faces)), full_dest=True, split_faces=faces,
        )
        d.add_adjoints(fields, adjoints)

    node = context.add_backward_node(backward, ttml.autograd.get_links(fields))
    for output in result:
        output.set_node(node)
    return result
