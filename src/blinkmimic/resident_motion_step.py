"""Placed translation, velocity and angular increment for the structured integrator."""

import os
import struct

import ttml
import ttnn

from . import resident_heading
from . import resident_ops as d
from .resident_rotation import placed_rotation


def _columns(tensor):
    return tensor if isinstance(tensor, tuple) else d.components(tensor)


def motion_step(rotation, dv, dw, velocity, angular, position, delta, angle, yaw, a, b, *, destinations=(), rotation_destinations=None):
    """Return the integrated motion, optionally with the composed rotation."""
    fields = (*rotation, *_columns(dv), *_columns(dw), *_columns(velocity), *_columns(angular),
              *_columns(position), *_columns(delta), *_columns(angle), *yaw)
    raw = tuple(map(d.raw, fields))
    if not all(t.shape == raw[0].shape and t.shape[3] == 1 and t.dtype == ttnn.float32
               and t.layout == ttnn.TILE_LAYOUT and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG for t in raw):
        return None
    constants = struct.unpack("<II", struct.pack("<ff", a, b))
    outputs = (*destinations[:6], None, None, None, *destinations[6:]) if destinations else ()
    ctx = d.context()
    grad_enabled = ctx.get_gradient_mode() == ttml.autograd.GradMode.ENABLED
    need_motion_grad = grad_enabled and any(x.get_requires_grad() for x in fields)
    compact_tape = False
    fused_reverse = False
    if rotation_destinations is None:
        result = resident_heading.run_tiles(raw, 12, "resident_motion_step.cpp", (0, 0),
                                            scratch=((8, 6), (9, 3)), full_dest=True, split_faces=True,
                                            core_data=constants, tail_outputs=outputs)
        rotation_tape = None
    else:
        matrix_grad = grad_enabled and any(x.get_requires_grad() for x in rotation)
        joint = matrix_grad and need_motion_grad and os.environ.get("BLINKMIMIC_ROTATION_JOINT_ADJOINT") == "1"
        recompute = joint and os.environ.get("BLINKMIMIC_RECOMPUTE_ROTATION_TAPE") == "1"
        compact_tape = ((not matrix_grad or joint) and tuple(raw[0].shape)[:2] == (1, 1)
                        and raw[0].shape[2] % 32 == 0
                        and os.environ.get("BLINKMIMIC_COMPACT_ROTATION_TAPE", "1") == "1")
        keep = matrix_grad and not recompute
        fused_reverse = (joint and keep and all(x.get_requires_grad() for x in rotation)
                         and len(set(map(id, fields))) == len(fields)
                         and os.environ.get("BLINKMIMIC_FUSED_GEOMETRY_ADJOINT", "1") == "1"
                         and os.environ.get("BLINKMIMIC_ROTATION_GRADIENT_CARRY", "1") == "1"
                         and os.environ.get("BLINKMIMIC_FUSED_MOTION_ACCUMULATION", "1") == "1")
        count = 22 if keep else 13
        targets = (*(outputs or (None,) * 12), *((None,) * (count - 9)), *(rotation_destinations or (None,) * 9))
        values = resident_heading.run_tiles(
            raw, 12 + count, "resident_motion_step.cpp", (0, 0, int(keep)),
            scratch=((8, 9), (9, 3), (11, 3)), full_dest=True, split_faces=True,
            core_data=constants, tail_outputs=targets, compute_defines=(("FUSED_MOTION_ROTATION", "1"),),
            compact_outputs=tuple(range(12, 12 + count - 9)) if compact_tape else (),
        )
        result, rotation_tape = values[:12], values[12:]

    def finish(motion):
        if rotation_tape is None:
            return motion
        axes = motion[6:9]
        next_rotation = placed_rotation(rotation, axes, result[6:9], prepared=rotation_tape, compact_tape=compact_tape)
        return motion, next_rotation

    if not need_motion_grad:
        return finish(tuple(map(d.leaf, result)))
    outputs = tuple(map(ttml.autograd.create_tensor, result))
    computed = (*range(21), 24, 25, 30, 31)

    def incoming(tensors, values):
        gradients = tuple(output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
                          for output, value in zip(tensors, values, strict=True))
        return tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                     if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in gradients)

    def assign(gradients, adjoint, merged):
        values = (*adjoint[:21], *gradients[9:12], *adjoint[21:23], gradients[11],
                  *gradients[6:9], *adjoint[23:25])
        for index in merged:
            fields[index].set_grad(values[index])
        d.add_adjoints(fields, tuple(value if index not in merged else None for index, value in enumerate(values)))

    def carry(values):
        return tuple(g for g in values if g is not None), sum(1 << i for i, g in enumerate(values) if g is not None)

    def motion_backward(gradients):
        # Position and input-angle adjoints are aliases of their incoming gradients.
        packed = (*raw[:21], *raw[24:27], *raw[30:32], *result[:6], *gradients)
        previous = ()
        if os.environ.get("BLINKMIMIC_FUSED_MOTION_ACCUMULATION", "1") == "1":
            previous = d.previous_adjoints(fields, computed, raw[0])
        carried, mask = carry(previous)
        rest = resident_heading.run_tiles((*packed, *carried), 25, "resident_motion_step.cpp",
                                          (1, len(carried)), scratch=((8, 6), (9, 3), (10, 2)),
                                          full_dest=True, split_faces=True, core_data=(*constants, mask))
        assign(gradients, rest, {index for index, g in zip(computed, previous) if g is not None})

    if not fused_reverse:
        def backward():
            motion_backward(incoming(outputs, result))

        node = ctx.add_backward_node(backward, ttml.autograd.get_links(fields))
        for output in outputs:
            output.set_node(node)
        return finish(outputs)

    rotation_outputs = tuple(map(ttml.autograd.create_tensor, rotation_tape[-9:]))
    tape_indices = tuple(range(21, 34)) if compact_tape else ()

    def backward():
        rotation_inputs = (*result[6:9], *raw[:9],
                           *incoming(rotation_outputs, rotation_tape[-9:]), *rotation_tape[:13])
        previous = d.previous_adjoints(fields, computed, raw[0])
        matrix_priors = previous[:9]
        matrix, matrix_mask = carry(matrix_priors)
        reference = (any(field.is_grad_initialized() for field in outputs[6:9])
                     or any(field.is_grad_initialized() and prior is None
                            for field, prior in zip(rotation, matrix_priors, strict=True)))
        if reference:
            derivatives = resident_heading.run_tiles(
                (*rotation_inputs, *matrix), 12, "resident_rodrigues_backward.cpp",
                (4 if matrix else 2, 1, len(matrix)), scratch=((8, 6), (9, 1), (10, 9)),
                full_dest=True, split_faces=True, core_data=(matrix_mask,) if matrix else (),
                compact_inputs=tape_indices,
            )
            for field, prior, grad in zip(rotation, matrix_priors, derivatives[:9], strict=True):
                if prior is None:
                    field.add_grad(grad)
                else:
                    field.set_grad(grad)
            for output, grad in zip(outputs[6:9], derivatives[9:], strict=True):
                output.add_grad(grad)
            motion_backward(incoming(outputs, result))
            return

        motion, mask = carry(previous[9:])
        gradients = incoming((*outputs[:6], *outputs[9:]), (*result[:6], *result[9:]))
        motion_inputs = (*raw[9:21], *raw[24:27], *raw[30:32], *result[:6], *gradients)
        result_grad = resident_heading.run_tiles(
            (*rotation_inputs, *matrix, *motion_inputs, *motion), 28, "resident_motion_step.cpp",
            (1, len(motion), len(matrix)),
            scratch=((8, 6), (9, 3), (10, 2), (11, 3), (12, 6), (13, 1), (14, 9), (17, 9)),
            full_dest=True, split_faces=True, core_data=(*constants, mask, matrix_mask),
            compute_defines=(("FUSED_GEOMETRY_REVERSE", "1"),), compact_inputs=tape_indices,
        )
        combined = (*gradients[:6], *result_grad[:3], *gradients[6:])
        merged = {*range(9), *(index for index, g in zip(computed[9:], previous[9:], strict=True) if g is not None)}
        assign(combined, result_grad[3:], merged)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links(fields))
    for output in (*outputs, *rotation_outputs):
        output.set_node(node)
    return outputs, rotation_outputs


def joint_step(fields, a, b, *, destinations=()):
    constants = struct.unpack("<III", struct.pack("<fff", a, b, a + b))
    raw = tuple(map(d.raw, fields))
    result = resident_heading.run_tiles(raw, 2, "resident_kinematic_affine.cpp", (2,),
                                        full_dest=True, split_rows=True, core_data=constants, tail_outputs=destinations)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(x.get_requires_grad() for x in fields):
        return tuple(map(d.leaf, result))
    outputs = tuple(map(ttml.autograd.create_tensor, result))

    def backward():
        gradients = tuple(output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
                          for output, value in zip(outputs, result, strict=True))
        gradients = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                          if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in gradients)
        rate, increment = resident_heading.run_tiles(gradients, 2, "resident_kinematic_affine.cpp", (3,),
                                                      full_dest=True, split_rows=True, core_data=constants)
        d.add_adjoints(fields, (gradients[0], gradients[0], rate, increment))

    node = ctx.add_backward_node(backward, ttml.autograd.get_links(fields))
    for output in outputs:
        output.set_node(node)
    return outputs
