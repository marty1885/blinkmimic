"""Build a packed G1 imagined observation and route its adjoint on device."""

from collections import Counter

import ttml
import ttnn

from . import resident_heading, resident_ops as d


def constants(default_q, scale):
    repeats = ttnn.Shape((1, 1, 32, 1))
    return tuple(ttnn.repeat(d.raw(value), repeats) for value in (default_q, scale))


def supported(value):
    return (value.dtype == ttnn.float32 and value.layout == ttnn.TILE_LAYOUT
            and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG)


def execute(values, rows, *, reverse=False, mask=0, pack_bf16=False):
    widths = (29, 29, 3, 1, 1, 1, 29, 6) if reverse else (99,)
    shapes = tuple((1, 1, rows, width) for width in widths)
    mixed = values[0].dtype == ttnn.bfloat16 if reverse else pack_bf16
    extra_buffers = ()
    if mixed:
        extra_buffers = ((2, 2, ttnn.bfloat16),) if reverse else ((18, 1, ttnn.bfloat16),)
    return resident_heading.run_tiles(
        values, len(widths), "resident_actor_obs_compute.cpp", (int(reverse), int(mixed)),
        full_dest=True, split_rows=True, output_shapes=shapes, work_pages=(rows // 32) * 4,
        dataflow_kernel="resident_actor_obs_dataflow.cpp", io_pages=(8, 4 if reverse else 1),
        dataflow_args=(int(reverse), mask, int(mixed)), core_data=(mask,),
        output_dtypes=(ttnn.bfloat16,) if pack_bf16 else None, auxiliary_buffers=extra_buffers,
    )


def assemble(fields, joint_offset, default_q, scale, bias, *, pack_bf16=False):
    if joint_offset.get_requires_grad() or bias.get_requires_grad():
        return None
    tensors = (*map(d.raw, fields), d.raw(joint_offset), default_q, scale, d.raw(bias))
    rows = tensors[0].shape[2]
    widths = (29, 29, 3, 1, 1, 1, 29, 6, 29, 29, 99, 99)
    heights = (rows,) * 9 + (32, 32, rows)
    if (rows % 32 or rows < 1024 or tensors[0].device().arch() != ttnn.Arch.BLACKHOLE
            or any(tuple(v.shape) != (1, 1, h, w) or not supported(v)
                   for v, h, w in zip(tensors, heights, widths, strict=True))):
        return None
    value, = execute(tensors, rows, pack_bf16=pack_bf16)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(f.get_requires_grad() for f in fields):
        return d.leaf(value)
    output = ttml.autograd.create_tensor(value)

    def backward():
        grad = output.get_grad()
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        duplicates = Counter(map(id, fields))
        mask = 0
        previous = []
        for i, (field, reference) in enumerate(zip(fields, tensors)):
            carry = None
            if duplicates[id(field)] == 1 and field.get_requires_grad() and field.is_grad_initialized():
                candidate = field.get_grad()
                if (supported(candidate) and candidate.shape == reference.shape
                        and candidate.padded_shape == reference.padded_shape):
                    carry = candidate
                    mask |= 1 << i
            previous.append(carry if carry is not None else reference)
        adjoints = execute((grad, scale, *previous), rows, reverse=True, mask=mask)
        for i, (field, adjoint) in enumerate(zip(fields, adjoints, strict=True)):
            if mask & (1 << i):
                field.set_grad(adjoint)
            elif field.get_requires_grad():
                field.add_grad(adjoint)

    output.set_node(ctx.add_backward_node(backward, ttml.autograd.get_links(fields)))
    return output
