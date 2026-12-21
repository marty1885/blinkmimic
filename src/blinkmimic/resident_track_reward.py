"""Fused tracking reward and its scalar error adjoints."""

import struct

import ttml
import ttnn

from . import resident_heading, resident_ops as d


def track(errors, penalties, scales, dt):
    fields = (*errors, *penalties)
    values = tuple(map(d.raw, fields))
    sample = values[0]
    rows = sample.shape[2]
    if (sample.device().arch() != ttnn.Arch.BLACKHOLE
            or rows < 1024 or rows % 32 or tuple(sample.shape) != (1, 1, rows, 1)
            or any(t.shape != sample.shape or t.padded_shape != sample.padded_shape
                   or t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
                   or tuple(t.tile.tile_shape) != (32, 32) or t.tile.transpose_of_faces
                   or t.tile.transpose_within_face or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   for t in values)):
        return None
    ctx = d.context()
    save = (ctx.get_gradient_mode() == ttml.autograd.GradMode.ENABLED
            and any(field.get_requires_grad() for field in fields))
    bits = struct.unpack("<7I", struct.pack("<7f", *scales, dt))
    tape_indices = tuple(range(6))
    outputs = resident_heading.run_tiles(
        values, 7 if save else 1, "resident_track_reward.cpp", (0, len(penalties), int(save)),
        full_dest=True, split_faces=True, core_data=bits, compact_outputs=tape_indices if save else (),
    )
    if not save:
        return d.leaf(outputs[0])
    reward = ttml.autograd.create_tensor(outputs[-1])

    def backward():
        grad = reward.get_grad()
        if grad.dtype != ttnn.float32:
            grad = ttnn.typecast(grad, ttnn.float32)
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        adjoints = resident_heading.run_tiles(
            (grad, *outputs[:-1]), 7, "resident_track_reward.cpp", (1, len(penalties), 1),
            full_dest=True, split_faces=True, core_data=bits, compact_inputs=tuple(range(1, 7)),
        )
        for field, derivative in zip(fields, (*adjoints[:6], *((adjoints[-1],) * len(penalties))), strict=True):
            if field.get_requires_grad():
                field.add_grad(derivative)

    reward.set_node(ctx.add_backward_node(backward, ttml.autograd.get_links(fields)))
    return reward
