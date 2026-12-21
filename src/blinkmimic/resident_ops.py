"""Device-only FP32 geometry and layout operations for TTML autograd."""

from collections import Counter
from functools import lru_cache
from itertools import accumulate
import os

import ttml
import ttnn

from . import resident_column_split as column_split
from . import resident_feature_concat as feature_concat
from . import resident_row_split as row_split
from . import resident_row_slice as row_slice


context = ttml.autograd.AutoContext.get_instance


def raw(tensor):
    return tensor.get_value(ttml.autograd.PreferredPrecision.NATIVE)


def leaf(value):
    return ttml.autograd.create_tensor(value, requires_grad=False)


def op(forward, backward, *inputs):
    values = tuple(map(raw, inputs))
    result = forward(*values)
    active = tuple(x.get_requires_grad() for x in inputs)
    ctx = context()
    if not any(active) or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return leaf(result)
    output = ttml.autograd.create_tensor(result)

    def back():
        gradients = backward(output.get_grad(), result, values, active)
        add_adjoints(inputs, gradients)

    output.set_node(ctx.add_backward_node(back, ttml.autograd.get_links(inputs)))
    return output


def add_adjoints(fields, adjoints):
    for field, grad in zip(fields, adjoints, strict=True):
        if grad is not None:
            field.add_grad(grad)


def previous_adjoints(fields, indices, reference):
    counts = Counter(map(id, fields))
    previous = []
    for index in indices:
        field = fields[index]
        grad = (field.get_grad() if counts[id(field)] == 1 and field.get_requires_grad()
                and field.is_grad_initialized() else None)
        if grad is not None and (grad.shape != reference.shape or grad.padded_shape != reference.padded_shape
                                 or grad.dtype != ttnn.float32 or grad.layout != ttnn.TILE_LAYOUT
                                 or grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                                 or tuple(grad.tile.tile_shape) != (32, 32)
                                 or grad.tile.transpose_within_face or grad.tile.transpose_of_faces):
            grad = None
        previous.append(grad)
    return tuple(previous)



def reduce_to(grad, target):
    dims = [i for i, (n, m) in enumerate(zip(grad.shape, target.shape, strict=True)) if n != m]
    return ttnn.sum(grad, dim=dims, keepdim=True) if dims else grad


def binary(fn, grad_x, grad_y, x, y):
    if isinstance(y, (int, float)):
        return op(lambda a: fn(a, float(y)), lambda g, z, v, _: (grad_x(g, v[0], y),), x)

    def backward(g, z, v, active):
        a, b = v
        return (reduce_to(grad_x(g, a, b), a) if active[0] else None,
                reduce_to(grad_y(g, a, b), b) if active[1] else None)

    return op(fn, backward, x, y)


def add(x, y, *, destination=None):
    fn = ttnn.add if destination is None else lambda a, b: ttnn.add(a, b, output_tensor=destination)
    return binary(fn, lambda g, *_: g, lambda g, *_: g, x, y)


def sub(x, y):
    return binary(ttnn.subtract, lambda g, *_: g, lambda g, *_: ttnn.neg(g), x, y)


def product_vjp(grad, values, active, fields):
    # Only matching tiles can share a pointwise program. Broadcast derivatives
    # still need the original reduction and duplicate input links keep order.
    if (os.environ.get("BLINKMIMIC_FUSED_POINTWISE_PRODUCT_VJP", "0") != "1"
            or not (active[0] or active[1]) or grad.device().arch() != ttnn.Arch.BLACKHOLE
            or any(t.shape != grad.shape or t.padded_shape != grad.padded_shape
                   or t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(t.tile.tile_shape) != (32, 32)
                   or t.tile.transpose_within_face or t.tile.transpose_of_faces
                   for t in (grad, *values[:2]))):
        return None
    indices = tuple(i for i in range(2) if active[i])
    previous = previous_adjoints(fields, indices, grad)
    if len(indices) == 1 and previous[0] is None:
        return None

    from . import resident_product

    operands = tuple(values[1 - i] for i in indices)
    fused = resident_product.run((grad,), operands, 1, 1, len(indices),
                                 previous=previous, share_left=len(indices) == 2)
    result = [None, None]
    for index, existing, derivative in zip(indices, previous, fused, strict=True):
        if existing is None:
            result[index] = derivative
        else:
            fields[index].set_grad(derivative)
    return tuple(result)


def mul(x, y):
    if isinstance(y, (int, float)):
        def backward(g, _z, _values, _active):
            if (os.environ.get("BLINKMIMIC_FUSED_POINTWISE_PRODUCT_VJP", "0") == "1"
                    and g.dtype == ttnn.float32 and g.layout == ttnn.TILE_LAYOUT
                    and g.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                    and g.device().arch() == ttnn.Arch.BLACKHOLE):
                previous, = previous_adjoints((x,), (0,), g)
                if previous is not None:
                    x.set_grad(ttnn.add(previous, g, input_tensor_b_activations=[P(U.MUL_UNARY_SFPU, float(y))]))
                    return (None,)
            return (ttnn.multiply(g, float(y)),)

        return op(lambda a: ttnn.multiply(a, float(y)), backward, x)

    def backward(g, _z, values, active):
        fused = product_vjp(g, values, active, (x, y))
        if fused is not None:
            return fused
        a, b = values
        return (reduce_to(ttnn.multiply(g, b), a) if active[0] else None,
                reduce_to(ttnn.multiply(g, a), b) if active[1] else None)

    return op(ttnn.multiply, backward, x, y)


def mac(a, b, c):
    def backward(g, z, values, active):
        x, y, bias = values
        fused = product_vjp(g, values, active, (a, b, c))
        if fused is None:
            fused = (reduce_to(ttnn.multiply(g, y), x) if active[0] else None,
                     reduce_to(ttnn.multiply(g, x), y) if active[1] else None)
        return (*fused, reduce_to(g, bias) if active[2] else None)

    return op(ttnn.mac, backward, a, b, c)


U = ttnn.UnaryOpType
P = ttnn.UnaryWithParam


def reciprocal(x):
    return unary(ttnn.reciprocal, lambda y, _: ttnn.neg(ttnn.square(y)), x,
                 slope=(U.SQUARE, U.NEG), from_output=True)


def div(x, y):
    return mul(x, 1.0 / y if isinstance(y, (int, float)) else reciprocal(y))


def unary(fn, derivative, x, *, slope=(), from_output=False):
    def backward(g, y, values, _active):
        value = y if from_output else values[0]
        if (slope and os.environ.get("BLINKMIMIC_FUSED_UNARY_VJP", "1") == "1"
                and g.dtype == value.dtype == ttnn.float32
                and g.layout == value.layout == ttnn.TILE_LAYOUT
                and g.shape == value.shape and g.padded_shape == value.padded_shape
                and g.device().arch() == ttnn.Arch.BLACKHOLE
                and g.memory_config() == value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                and all(tuple(t.tile.tile_shape) == (32, 32) and not t.tile.transpose_of_faces
                        and not t.tile.transpose_within_face for t in (g, value))):
            return (ttnn.multiply(g, value, input_tensor_b_activations=slope),)
        return (ttnn.multiply(g, derivative(y, values[0])),)

    return op(fn, backward, x)


def exp(x):
    return unary(ttnn.exp, lambda y, _: y, x)


def sqrt(x):
    return unary(ttnn.sqrt, lambda y, _: ttnn.multiply(ttnn.reciprocal(y), 0.5), x,
                 slope=(U.RECIP, P(U.MUL_UNARY_SFPU, 0.5)), from_output=True)


def square(x):
    return unary(ttnn.square, lambda _, x: ttnn.multiply(x, 2.0), x,
                 slope=(P(U.MUL_UNARY_SFPU, 2.0),))


def sin(x):
    return unary(ttnn.sin, lambda _, x: ttnn.cos(x), x, slope=(U.COS,))


def cos(x):
    return unary(ttnn.cos, lambda _, x: ttnn.neg(ttnn.sin(x)), x, slope=(U.SIN, U.NEG))


def atan(x):
    return unary(ttnn.atan, lambda _, x: ttnn.reciprocal(ttnn.add(ttnn.square(x), 1.0)), x,
                 slope=(U.SQUARE, P(U.ADD_UNARY_SFPU, 1.0), U.RECIP))


def acos(x):
    return unary(ttnn.acos, lambda _, x: ttnn.neg(ttnn.rsqrt(ttnn.rsub(ttnn.square(x), 1.0))), x,
                 slope=(U.SQUARE, P(U.RSUB, 1.0), U.RSQRT, U.NEG))


def absval(x):
    return unary(ttnn.abs, lambda _, x: ttnn.sign(x), x, slope=(U.SIGN,))


def relu(x):
    return unary(ttnn.relu, lambda _, x: ttnn.gt(x, 0.0), x, slope=(U.GTZ,))


def sigmoid(x):
    def backward(g, y, _values, _active):
        if os.environ.get("BLINKMIMIC_FUSED_SIGMOID_VJP", "1") == "1":
            from .resident_pointwise_adjoint import sigmoid_adjoint

            gradient, accumulated = sigmoid_adjoint(g, y, x)
            if accumulated:
                x.set_grad(gradient)
                return (None,)
            if gradient is not None:
                return (gradient,)
        return (ttnn.multiply(g, ttnn.multiply(y, ttnn.rsub(y, 1.0))),)

    return op(ttnn.sigmoid, backward, x)


def tanh(x):
    return unary(ttnn.tanh, lambda y, _: ttnn.rsub(ttnn.square(y), 1.0), x,
                 slope=(U.SQUARE, P(U.RSUB, 1.0)), from_output=True)


def fused_elu_adjoint(grad, result, destination=None):
    operands = (grad, result) if destination is None else (grad, result, destination)
    if (grad.device().arch() != ttnn.Arch.BLACKHOLE
            or result.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            or any((value is not result and value.dtype != ttnn.bfloat16) or value.shape != result.shape
                   or value.padded_shape != result.padded_shape or value.layout != ttnn.TILE_LAYOUT
                   or tuple(value.tile.tile_shape) != (32, 32) or value.tile.transpose_within_face
                   or value.tile.transpose_within_face
                   or value.memory_config() not in ((ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
                                                    if value is grad else (ttnn.DRAM_MEMORY_CONFIG,))
                   for value in operands)):
        return None
    if result.dtype == ttnn.bfloat8_b or grad.memory_config() == ttnn.L1_MEMORY_CONFIG:
        from . import resident_elu_mixed

        return resident_elu_mixed.execute(grad, result, destination)

    from . import resident_heading

    targets = (destination,) if destination is not None else ()
    return resident_heading.run_tiles((grad, result), 1, "resident_elu_adjoint.cpp",
                                      scratch=((8, 1), (9, 1)), tail_outputs=targets,
                                      dtype=ttnn.bfloat16)[0]


def elu(x):
    def backward(grad, result, values, _active):
        original = values[0]
        if os.environ.get("BLINKMIMIC_NATIVE_ELU_ADJOINT", "1") == "1" and original.dtype == ttnn.bfloat16:
            fused = fused_elu_adjoint(grad, result)
            if fused is not None:
                return (fused,)
        slope = ttnn.where(ttnn.gt(original, 0.0), 1.0, ttnn.add(result, 1.0))
        return (ttnn.multiply(grad, slope),)

    return op(ttnn.elu, backward, x)


def clip(x, low, high):
    return unary(lambda v: ttnn.clip(v, low, high),
                 lambda _, v: ttnn.logical_and(ttnn.ge(v, low), ttnn.le(v, high)), x)


def select(mask, x, y):
    return op(lambda a, b: ttnn.where(mask, a, b),
              lambda g, z, v, active: (
                  reduce_to(ttnn.where(mask, g, 0.0), v[0]) if active[0] else None,
                  reduce_to(ttnn.where(mask, 0.0, g), v[1]) if active[1] else None,
              ), x, y)


def cast(x, dtype, *, destination=None, gradient_destination=None):
    if raw(x).dtype == dtype:
        return x

    def backward(grad, _result, values, _active):
        return (ttnn.typecast(grad, values[0].dtype, output_tensor=gradient_destination),)

    return op(lambda a: ttnn.typecast(a, dtype, output_tensor=destination), backward, x)


def sum_dim(x, dims):
    dims = [dims] if isinstance(dims, int) else dims
    return op(lambda a: ttnn.sum(a, dim=dims, keepdim=True),
              lambda g, z, v, _: (ttnn.add(ttnn.zeros_like(v[0]), g),), x)


def mean(x):
    return div(sum_dim(x, [2, 3]), x.shape()[2] * x.shape()[3])


@lru_cache(maxsize=8)
def dram_banks(device):
    return ttnn.device.get_memory_view(device, ttnn.BufferType.DRAM).num_banks


def can_narrow(value, dim, start, end):
    if (os.environ.get("BLINKMIMIC_NARROW_TAPE") != "1"
            or dim not in (0, 1, 2) or value.layout != ttnn.TILE_LAYOUT
            or value.dtype not in (ttnn.float32, ttnn.bfloat16)
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
        return False
    padded = tuple(value.padded_shape)
    tile = value.tile
    if (padded[:dim] != (1,) * dim or tuple(tile.tile_shape) != (32, 32)
            or tile.transpose_within_face or tile.transpose_of_faces
            or dim == 2 and (start % 32 or end % 32)):
        return False
    if dim == 2:
        pages = start // 32 * (padded[3] // 32)
    elif dim == 1:
        pages = start * (padded[2] // 32) * (padded[3] // 32)
    else:
        pages = start * padded[1] * (padded[2] // 32) * (padded[3] // 32)
    return pages % dram_banks(value.device()) == 0


def raw_slice(x, start, end, dim):
    if can_narrow(x, dim, start, end):
        return ttnn.narrow(x, dim, start, end - start)
    if dim == 2:
        projected = row_slice.execute(x, start, 0, end - start, end - start)
        if projected is not None:
            return projected
    if dim == 3:
        from . import resident_column_split

        projected = resident_column_split.narrow(x, start, end)
        if projected is not None:
            return projected
    starts = [0] * 4
    ends = list(x.shape)
    starts[dim], ends[dim] = start, end
    return ttnn.slice(x, starts, ends)


def take(x, start, end, dim=3):
    n = x.shape()[dim]
    if start == 0 and end == n:
        return x

    def backward(g, z, v, _):
        if dim == 2:
            scattered = row_slice.execute(g, 0, start, end - start, n)
            if scattered is not None:
                return (scattered,)
        if can_narrow(v[0], dim, start, end):
            result = ttnn.zeros_like(v[0], dtype=g.dtype)
            ttnn.copy(g, ttnn.narrow(result, dim, start, end - start))
            return (result,)
        # Tile padding represents hardware padding, so use concat to insert
        # arbitrary logical offsets, including single-feature offsets.
        parts = []
        for width, value in ((start, None), (end - start, g), (n - end, None)):
            if width:
                shape = list(g.shape)
                shape[dim] = width
                if value is None:
                    value = ttnn.empty(shape, dtype=g.dtype, layout=ttnn.TILE_LAYOUT, device=g.device())
                    ttnn.fill(value, 0.0, output_tensor=value)
                parts.append(value)
        return (ttnn.concat(parts, dim=dim),)

    return op(lambda a: raw_slice(a, start, end, dim), backward, x)


def layout(x, target, memory=None):
    value = raw(x)
    if value.layout == target and (memory is None or value.memory_config() == memory):
        return x
    return op(lambda a: ttnn.to_layout(a, target, memory_config=memory),
              lambda g, z, v, _: (ttnn.to_layout(g, v[0].layout, memory_config=ttnn.DRAM_MEMORY_CONFIG),), x)


def fused_split_enabled(dim):
    if dim == 2:
        return os.environ.get("BLINKMIMIC_FUSE_ROW_SPLITS") == "1"
    if dim in (0, 1):
        return os.environ.get("BLINKMIMIC_FUSE_FK_SPLITS") == "1"
    return False


def cat(*tensors, dim=3, memory=None, alias=None):
    def backward(g, z, values, active):
        if dim == 3:
            widths = tuple(value.shape[dim] for value in values)
            ranges = tuple((start, width) for start, width, needed in
                           zip(accumulate(widths, initial=0), widths, active) if needed)
            previous = []
            live_inputs = [tensor for tensor, needed in zip(tensors, active, strict=True) if needed]
            if os.environ.get("BLINKMIMIC_FUSED_COLUMN_ACCUMULATION", "1") == "1":
                counts = Counter(map(id, live_inputs))
                for tensor in live_inputs:
                    prior = tensor.get_grad() if counts[id(tensor)] == 1 and tensor.is_grad_initialized() else None
                    if prior is not None:
                        target = raw(tensor)
                        if (prior.shape != target.shape or prior.padded_shape != target.padded_shape
                                or prior.dtype != ttnn.float32 or prior.layout != ttnn.TILE_LAYOUT
                                or prior.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                                or tuple(prior.tile.tile_shape) != (32, 32) or prior.tile.transpose_within_face
                                or prior.tile.transpose_of_faces):
                            prior = None
                    previous.append(prior)
            split_gradients = column_split.execute(g, ranges, previous)
            if split_gradients is not None:
                live = iter(split_gradients)
                if previous:
                    updated = []
                    for tensor, prior, grad in zip(live_inputs, previous, live, strict=True):
                        if prior is None:
                            updated.append(grad)
                        else:
                            tensor.set_grad(grad)
                            updated.append(None)
                    live = iter(updated)
                return tuple(next(live) if needed else None for needed in active)
        if (fused_split_enabled(dim) and all(active)
                and all(value.shape[dim] == values[0].shape[dim] for value in values)
                and row_split.supported(g, values[0].shape[dim], len(values), dim)
                and not can_narrow(g, dim, values[0].shape[dim], 2 * values[0].shape[dim])):
            return row_split.execute(g, values[0].shape[dim], len(values), dim)
        start = 0
        gradients = []
        for value, needs_grad in zip(values, active, strict=True):
            end = start + value.shape[dim]
            gradients.append(raw_slice(g, start, end, dim) if needs_grad else None)
            start = end
        return gradients

    def forward(*values):
        if alias is not None:
            return alias
        packed = feature_concat.execute(values, memory) if dim == 3 else None
        return packed if packed is not None else ttnn.concat(values, dim=dim, memory_config=memory)

    return op(forward, backward, *tensors)


def split(x, *widths, dim=3):
    if sum(widths) != x.shape()[dim] or any(width <= 0 for width in widths):
        raise ValueError(f"Split widths {widths} do not match dimension {dim} of {x.shape()}")
    if len(widths) == 1:
        return (x,)
    value = raw(x)
    ranges = tuple(zip(accumulate(widths, initial=0), widths))
    native = column_split.execute(value, ranges) if dim == 3 else None
    if native is not None:
        values = native
    elif (fused_split_enabled(dim) and all(width == widths[0] for width in widths)
            and row_split.supported(value, widths[0], len(widths), dim)
            and not can_narrow(value, dim, widths[0], 2 * widths[0])):
        values = row_split.execute(value, widths[0], len(widths), dim)
    else:
        start = 0
        values = []
        for width in widths:
            values.append(raw_slice(value, start, start + width, dim))
            start += width
    ctx = context()
    if not x.get_requires_grad() or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return tuple(map(leaf, values))
    outputs = tuple(ttml.autograd.create_tensor(value) for value in values)

    def backward():
        live = [output.get_grad() if output.is_grad_initialized() else None for output in outputs]
        dtypes = {grad.dtype for grad in live if grad is not None}
        dtype = next(iter(dtypes)) if len(dtypes) == 1 else value.dtype
        gradients = [ttnn.zeros_like(v, dtype=dtype) if g is None
                     else g if g.dtype == dtype else ttnn.typecast(g, dtype)
                     for g, v in zip(live, values, strict=True)]
        x.add_grad(ttnn.concat(gradients, dim=dim))

    node = ctx.add_backward_node(backward, ttml.autograd.get_links((x,)))
    for output in outputs:
        output.set_node(node)
    return outputs


def components(x):
    return split(x, *([1] * x.shape()[3]))


def _unflatten_bodies(x, count):
    _, _, rows, features = x.shape
    sticks = ttnn.untilize(x)
    split = ttnn.reshape(sticks, [1, rows, count, features // count])
    return ttnn.to_layout(ttnn.transpose(split, 1, 2), ttnn.TILE_LAYOUT)


def _flatten_bodies(x):
    _, count, rows, features = x.shape
    sticks = ttnn.transpose(ttnn.untilize(x), 1, 2)
    return ttnn.to_layout(ttnn.reshape(sticks, [1, 1, rows, count * features]), ttnn.TILE_LAYOUT)


def unflatten_bodies(x, count):
    return op(lambda value: _unflatten_bodies(value, count), lambda grad, *_: (_flatten_bodies(grad),), x)


def flatten_bodies(x):
    count = x.shape()[1]
    return op(_flatten_bodies, lambda grad, *_: (_unflatten_bodies(grad, count),), x)


def _pack_fields(x):
    from . import resident_packed_fields

    direct = resident_packed_fields.execute(x, unpack=False)
    if direct is not None:
        return direct
    _, groups, rows, fields = x.shape
    by_field = ttnn.untilize(ttnn.transpose(x, 2, 3))
    ordered = ttnn.permute(by_field, (2, 1, 0, 3))
    return ttnn.to_layout(ttnn.reshape(ordered, [fields, groups, rows // 32, 32]), ttnn.TILE_LAYOUT)


def _unpack_fields(x):
    from . import resident_packed_fields

    direct = resident_packed_fields.execute(x, unpack=True)
    if direct is not None:
        return direct
    fields, groups, tiles, width = x.shape
    sticks = ttnn.reshape(ttnn.untilize(x), [fields, groups, 1, tiles * width])
    by_row = ttnn.permute(sticks, (2, 1, 0, 3))
    return ttnn.transpose(ttnn.to_layout(by_row, ttnn.TILE_LAYOUT), 2, 3)


def pack_fields(x):
    """Store batch lanes in both tile dimensions, with one plane per component."""
    return op(_pack_fields, lambda grad, *_: (_unpack_fields(grad),), x)


def unpack_fields(x):
    return op(_unpack_fields, lambda grad, *_: (_pack_fields(grad),), x)
