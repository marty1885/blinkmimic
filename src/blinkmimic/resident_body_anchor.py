"""Fused reanchoring and body-position adjoints on packed geometry."""

import os

import ttml
import ttnn

from . import resident_heading, resident_ops as d


def errors(body, reference, root, anchor, cosine, sine):
    if os.environ.get("BLINKMIMIC_FUSED_BODY_ANCHOR", "0") != "1":
        return None
    if any(field.get_requires_grad() for field in (*reference, *root)):
        return None
    fields = (*body, *reference, *root, *anchor[:2], cosine, sine)
    raw = tuple(map(d.raw, fields))
    first = raw[0]
    if (first.device().arch() != ttnn.Arch.BLACKHOLE or first.shape[0] != 1 or first.shape[3] != 32
            or first.shape[1] <= 1
            or any(t.shape != first.shape for t in raw[:6])
            or any(tuple(t.shape) != (1, 1, first.shape[2], 32) for t in raw[6:])
            or any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(t.tile.tile_shape) != (32, 32)
                   or t.tile.transpose_of_faces or t.tile.transpose_within_face for t in raw)):
        return None

    context = d.context()
    body_pages = (first.shape[2] + 31) // 32

    def run(inputs, reverse):
        count, mask = (5, 0b0110000) if reverse else (3, 0b1111111000000)
        return resident_heading.run_tiles(
            inputs, count, "resident_body_anchor_compute.cpp", (int(reverse),), full_dest=True,
            dataflow_kernel="resident_body_anchor_dataflow.cpp", dataflow_args=(body_pages, mask),
        )

    values = run(raw, False)
    tracked = (*body, *anchor[:2], cosine, sine)
    if (context.get_gradient_mode() != ttml.autograd.GradMode.ENABLED
            or not any(field.get_requires_grad() for field in tracked)):
        return tuple(map(d.leaf, values))
    result = tuple(map(ttml.autograd.create_tensor, values))

    def backward():
        gradients = []
        for value, output in zip(values, result, strict=True):
            grad = output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
            if grad.dtype != ttnn.float32:
                grad = ttnn.typecast(grad, ttnn.float32)
            if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
            gradients.append(grad)

        gx, gy, gz = gradients
        dx, dy, dz, dc, ds = run((gx, gy, *raw[3:5], *raw[6:8], gz), True)
        reduced = tuple(ttnn.sum(grad, dim=1, keepdim=True) if field.get_requires_grad() else None
                        for field, grad in zip(tracked[3:], (gx, gy, dc, ds), strict=True))
        d.add_adjoints(tracked, (dx, dy, dz, *reduced))

    node = context.add_backward_node(backward, ttml.autograd.get_links(tracked))
    for output in result:
        output.set_node(node)
    return result
