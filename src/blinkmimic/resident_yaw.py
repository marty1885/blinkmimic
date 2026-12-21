"""Rotate groups of vector components and accumulate their yaw adjoints."""

import os

import ttml
import ttnn

from . import resident_heading, resident_ops as d


def rotate(cosine, sine, x_fields, y_fields, *, sine_sign=1):
    if os.environ.get("BLINKMIMIC_GROUPED_YAW", "0") != "1":
        return None
    count = len(x_fields)
    fields = (cosine, sine, *x_fields, *y_fields)
    raw = tuple(map(d.raw, fields))
    first = raw[0]
    if (first.device().arch() != ttnn.Arch.BLACKHOLE or count not in (1, 2, 3)
            or first.shape[3] not in (1, 32)
            or any(value.shape != first.shape or value.padded_shape != first.padded_shape
                   or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
                   or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(value.tile.tile_shape) != (32, 32)
                   or value.tile.transpose_of_faces or value.tile.transpose_within_face
                   for value in raw)):
        return None
    faces = first.shape[3] == 1
    kernel = "resident_yaw_compute.cpp"
    flags = (count, int(faces), int(sine_sign < 0))
    output = resident_heading.run_tiles(raw, 2 * count, kernel, (0, *flags), full_dest=True, split_faces=faces)
    context = d.context()
    if (context.get_gradient_mode() != ttml.autograd.GradMode.ENABLED
            or not any(field.get_requires_grad() for field in fields)):
        return tuple(d.leaf(value) for value in (*output[::2], *output[1::2]))
    tensors = tuple(map(ttml.autograd.create_tensor, output))

    def backward():
        incoming = tuple(tensor.get_grad() if tensor.is_grad_initialized() else ttnn.zeros_like(value)
                         for tensor, value in zip(tensors, output, strict=True))
        incoming = tuple(ttnn.typecast(grad, ttnn.float32) if grad.dtype != ttnn.float32 else grad
                         for grad in incoming)
        incoming = tuple(ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
                         if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG else grad for grad in incoming)
        values = resident_heading.run_tiles((*raw, *incoming), 2 * count + 2, kernel, (1, *flags),
                                            full_dest=True, split_faces=faces)
        d.add_adjoints(fields, (*values[-2:], *values[:2 * count:2], *values[1:2 * count:2]))

    node = context.add_backward_node(backward, ttml.autograd.get_links(fields))
    for tensor in tensors:
        tensor.set_node(node)
    return (*tensors[::2], *tensors[1::2])


def vector(cosine, sine, value, *, sine_sign=1):
    if os.environ.get("BLINKMIMIC_GROUPED_YAW", "0") != "1":
        return None
    fields = cosine, sine, value
    raw = tuple(map(d.raw, fields))
    c, s, vector = raw
    if (c.device().arch() != ttnn.Arch.BLACKHOLE or c.shape != s.shape
            or c.shape[3] != 1 or vector.shape[3] != 3
            or tuple(c.shape)[:3] != tuple(vector.shape)[:3]
            or any(t.padded_shape != c.padded_shape or t.dtype != ttnn.float32
                   or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(t.tile.tile_shape) != (32, 32)
                   or t.tile.transpose_of_faces or t.tile.transpose_within_face for t in raw)):
        return None
    kernel = "resident_yaw_vector_compute.cpp"
    negative = int(sine_sign < 0)
    output, = resident_heading.run_tiles(
        raw, 1, kernel, (0, negative), split_faces=True, output_shapes=(vector.shape,),
    )
    context = d.context()
    if (context.get_gradient_mode() != ttml.autograd.GradMode.ENABLED
            or not any(field.get_requires_grad() for field in fields)):
        return d.leaf(output)
    result = ttml.autograd.create_tensor(output)

    def backward():
        grad = result.get_grad()
        if grad.dtype != ttnn.float32:
            grad = ttnn.typecast(grad, ttnn.float32)
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        adjoints = resident_heading.run_tiles(
            (*raw, grad), 3, kernel, (1, negative), split_faces=True,
            output_shapes=tuple(t.shape for t in raw),
        )
        d.add_adjoints(fields, adjoints)

    result.set_node(context.add_backward_node(backward, ttml.autograd.get_links(fields)))
    return result
