"""A packed joint-tree level and its analytical adjoint."""

import numpy as np
import ttnn
import ttml

from . import resident_heading
from . import resident_ops as d


def execute(rotation, position, velocity, angular, sine, cosine, speed, axes, offsets, fixed):
    inputs = (*rotation, *position, *velocity, *angular, sine, cosine, speed)
    raw = tuple(map(d.raw, inputs))
    shape = raw[0].shape
    bodies = len(axes)
    if shape[1] != bodies or shape[2] % 32 or shape[3] != 32 or not all(
        value.shape == shape and value.dtype == ttnn.float32 and value.layout == ttnn.TILE_LAYOUT
        and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG for value in raw
    ):
        return None

    constants = []
    fields = np.concatenate((offsets[..., 0], fixed.reshape(bodies, 9)), axis=1).astype(np.float32)
    for axis, body in zip(axes, fields.view(np.uint32), strict=True):
        constants.extend((axis, *map(int, body)))
    common = dict(full_dest=True, split_rows=True, core_data=tuple(constants))
    pages = shape[2] // 32
    result = resident_heading.run_tiles(
        raw, 18, "resident_fk_level.cpp", (0, pages, bodies), scratch=((8, 9), (9, 3)), **common,
    )
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(x.get_requires_grad() for x in inputs):
        outputs = tuple(map(d.leaf, result))
    else:
        outputs = tuple(map(ttml.autograd.create_tensor, result))

        def backward():
            gradients = []
            for tensor, value in zip(outputs, result, strict=True):
                grad = tensor.get_grad() if tensor.is_grad_initialized() else ttnn.zeros_like(value)
                if grad.dtype != ttnn.float32:
                    grad = ttnn.typecast(grad, ttnn.float32)
                if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                    grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
                gradients.append(grad)
            derivatives = resident_heading.run_tiles(
                (*raw[:9], *raw[15:], *gradients), 15, "resident_fk_level.cpp", (1, pages, bodies),
                scratch=((8, 9), (9, 3), (10, 9), (11, 3)), **common,
            )
            adjoints = (*derivatives[:9], *gradients[:3], *gradients[12:15], *derivatives[9:])
            for value, grad in zip(inputs, adjoints, strict=True):
                if value.get_requires_grad():
                    value.add_grad(grad)

        node = ctx.add_backward_node(backward, ttml.autograd.get_links(inputs))
        for output in outputs:
            output.set_node(node)
    return outputs[:3], outputs[3:12], outputs[12:15], outputs[15:]
