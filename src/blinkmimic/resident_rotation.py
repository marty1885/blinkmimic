"""FP32 Rodrigues map and its analytical vector-Jacobian product."""

import os

import ttml
import ttnn

from . import resident_heading
from . import resident_ops as d
from . import resident_product as product


def columns(value):
    return tuple(d.raw_slice(value, i, i + 1, 3) for i in range(value.shape[-1]))


def placed_rotation(matrix, vector, axes, *, destinations=(), prepared=None, compact_tape=False):
    lhs = tuple(map(d.raw, matrix))
    split_faces = os.environ.get("BLINKMIMIC_ROTATION_FACE_SHARDS") == "1"
    face_math = split_faces and os.environ.get("BLINKMIMIC_ROTATION_FACE_MATH") == "1"
    ctx = d.context()
    grad_enabled = ctx.get_gradient_mode() == ttml.autograd.GradMode.ENABLED
    matrix_grad = grad_enabled and any(field.get_requires_grad() for field in matrix)
    angle_fields = vector if isinstance(vector, tuple) else (vector,)
    angle_grad = grad_enabled and any(field.get_requires_grad() for field in angle_fields)
    joint = matrix_grad and angle_grad and os.environ.get("BLINKMIMIC_ROTATION_JOINT_ADJOINT") == "1"
    recompute = joint and face_math and os.environ.get("BLINKMIMIC_RECOMPUTE_ROTATION_TAPE") == "1"
    discard = not matrix_grad or recompute
    result = prepared
    if result is None:
        result = resident_heading.run_tiles(
            (*axes, *lhs), 13 if discard else 22, "resident_rodrigues_compute.cpp",
            (2 if split_faces else 1, int(face_math), int(discard)), scratch=((8, 9), (9, 2)),
            full_dest=True, split_faces=split_faces, tail_outputs=destinations,
        )
    coefficients, values = result[:4], result[-9:]
    expansion = result[4:13] if not discard else ()
    if not (matrix_grad or angle_grad):
        return tuple(map(d.leaf, values))

    outputs = tuple(map(ttml.autograd.create_tensor, values))

    def backward():
        grad = tuple(output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
                     for output, value in zip(outputs, values, strict=True))
        left_grad, angle_derivative = (), ()
        carry_mask = 0
        previous = ()
        if (joint and face_math and not recompute
                and os.environ.get("BLINKMIMIC_ROTATION_GRADIENT_CARRY", "1") == "1"):
            previous = d.previous_adjoints(matrix, range(9), lhs[0])
            carry_mask = sum(1 << i for i, v in enumerate(previous) if v is not None)
        if angle_grad:
            incoming = tuple(ttnn.to_memory_config(field, ttnn.DRAM_MEMORY_CONFIG)
                             if field.memory_config() != ttnn.DRAM_MEMORY_CONFIG else field for field in grad)
            tape = (*axes, *lhs, *incoming, *coefficients)
            if joint:
                carried = tuple(v for v in previous if v is not None)
                schedule = (4, int(face_math), len(carried)) if carried else (3 if recompute else 2, int(face_math), 0)
                derivative = resident_heading.run_tiles(
                    (*tape, *expansion, *carried), 12, "resident_rodrigues_backward.cpp",
                    schedule, core_data=(carry_mask,) if carried else (),
                    scratch=((8, 6), (9, 1), (10, 9), (11, 9)) if recompute else ((8, 6), (9, 1), (10, 9)),
                    split_faces=split_faces, full_dest=face_math,
                    compact_inputs=tuple(range(21, 25 + len(expansion))) if compact_tape else (),
                )
                left_grad, angle_derivative = derivative[:9], derivative[9:]
            else:
                angle_derivative = resident_heading.run_tiles(
                    tape, 3, "resident_rodrigues_backward.cpp",
                    (1, int(face_math), 0), scratch=((8, 6), (9, 1), (10, 9)), split_faces=split_faces, full_dest=face_math,
                    compact_inputs=(21, 22, 23, 24) if compact_tape else (),
                )
            if isinstance(vector, tuple):
                for field, derivative in zip(vector, angle_derivative, strict=True):
                    if field.get_requires_grad():
                        field.add_grad(derivative)
            else:
                vector.add_grad(ttnn.concat(angle_derivative, dim=3))
        if matrix_grad:
            if not left_grad:
                left_grad = product.run(grad, product.transpose(expansion, 3, 3), 3, 3, 3)
            for i, (field, derivative) in enumerate(zip(matrix, left_grad, strict=True)):
                if carry_mask & (1 << i):
                    field.set_grad(derivative)
                elif field.get_requires_grad():
                    field.add_grad(derivative)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links((*matrix, *angle_fields)))
    for output in outputs:
        output.set_node(node)
    return outputs


def rodrigues(vector, matrix=None):
    v = d.raw(vector)
    x, y, z = columns(v)
    fused = (os.environ.get("BLINKMIMIC_FUSED_RODRIGUES") == "1" and
             all(component.dtype == ttnn.float32 and component.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                 for component in (x, y, z)))
    adjoint = fused and os.environ.get("BLINKMIMIC_FUSED_RODRIGUES_ADJOINT") == "1"
    if not adjoint:
        tt = ttnn.sum(ttnn.square(v), dim=3, keepdim=True)
    placed = adjoint and matrix is not None and all(
        value.shape == x.shape and value.dtype == ttnn.float32 and value.layout == ttnn.TILE_LAYOUT
        and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG for value in map(d.raw, matrix)
    )
    if placed:
        return placed_rotation(matrix, vector, (x, y, z))
    if fused:
        rows = v.shape[2]
        l1_outputs = int(os.environ.get("BLINKMIMIC_SO3_L1_TAPE", "0")) if rows <= 2048 else 0
        if not 0 <= l1_outputs <= 9:
            raise ValueError("L1 rotation tape must select zero to nine matrix planes")
        result = resident_heading.run_tiles(
            (x, y, z), 13, "resident_rodrigues_compute.cpp", (0, 0, 0), l1_outputs=l1_outputs
        )
        values, (a, b, a_prime, b_prime) = result[:9], result[9:]
    else:
        denom = ttnn.add(tt, 1e-12)
        theta = ttnn.sqrt(denom)
        a = ttnn.multiply(ttnn.sin(theta), ttnn.reciprocal(theta))
        half = ttnn.multiply(theta, 0.5)
        b = ttnn.multiply(ttnn.square(ttnn.multiply(ttnn.sin(half), ttnn.reciprocal(half))), 0.5)
        bx, by, bz = (ttnn.multiply(b, component) for component in (x, y, z))
        ax, ay, az = (ttnn.multiply(a, component) for component in (x, y, z))
        xy, xz, yz = ttnn.multiply(bx, y), ttnn.multiply(bx, z), ttnn.multiply(by, z)
        diagonal = ttnn.rsub(ttnn.multiply(tt, b), 1.0)
        values = (ttnn.mac(bx, x, diagonal), ttnn.subtract(xy, az), ttnn.add(xz, ay),
                  ttnn.add(xy, az), ttnn.mac(by, y, diagonal), ttnn.subtract(yz, ax),
                  ttnn.subtract(xz, ay), ttnn.add(yz, ax), ttnn.mac(bz, z, diagonal))
    ctx = d.context()
    if not vector.get_requires_grad() or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        if matrix is None:
            return tuple(map(d.leaf, values))
        return product.product(matrix, tuple(map(d.leaf, values)), 3, 3, 3)
    outputs = tuple(ttml.autograd.create_tensor(value) for value in values)

    def backward():
        g = tuple(output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
                  for output, value in zip(outputs, values, strict=True))
        if adjoint:
            packed = (x, y, z, *g, a, b, a_prime, b_prime)
            args = tuple(ttnn.to_memory_config(field, ttnn.DRAM_MEMORY_CONFIG)
                         if field.memory_config() != ttnn.DRAM_MEMORY_CONFIG else field for field in packed)
            grad = resident_heading.run_tiles(args, 3, "resident_rodrigues_backward.cpp", (0, 0, 0), scratch=((8, 6), (9, 1)))
            vector.add_grad(ttnn.concat(grad, dim=3))
            return
        skew = ttnn.concat([ttnn.subtract(g[7], g[5]), ttnn.subtract(g[2], g[6]), ttnn.subtract(g[3], g[1])], dim=3)
        trace = ttnn.add(ttnn.add(g[0], g[4]), g[8])
        gv_and_gtv = product.run((*g, *product.transpose(g, 3, 3)), (x, y, z), 6, 3, 1, use_l1=True)
        gv = ttnn.concat(gv_and_gtv[:3], dim=3)
        gtv = ttnn.concat(gv_and_gtv[3:], dim=3)
        sym_v = ttnn.subtract(ttnn.add(gv, gtv), ttnn.multiply(v, ttnn.multiply(trace, 2.0)))
        da = ttnn.sum(ttnn.multiply(v, skew), dim=3, keepdim=True)
        db = ttnn.subtract(ttnn.sum(ttnn.multiply(v, gv), dim=3, keepdim=True), ttnn.multiply(tt, trace))
        if fused:
            apr, bpr = a_prime, b_prime
        else:
            tiny = ttnn.lt(tt, 0.01)
            inv = ttnn.reciprocal(denom)
            # Taylor expansions avoid cancellation near zero rotation.
            apr = ttnn.where(tiny, ttnn.mac(tt, 1.0 / 60, -1.0 / 6),
                                 ttnn.multiply(ttnn.subtract(ttnn.cos(theta), a), ttnn.multiply(inv, 0.5)))
            bpr = ttnn.where(tiny, ttnn.mac(tt, 1.0 / 360, -1.0 / 24),
                                 ttnn.multiply(ttnn.subtract(ttnn.multiply(a, 0.5), b), inv))
        radial = ttnn.multiply(ttnn.mac(db, bpr, ttnn.multiply(da, apr)), 2.0)
        grad = ttnn.mac(v, radial, ttnn.mac(sym_v, b, ttnn.multiply(skew, a)))
        vector.add_grad(grad)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links((vector,)))
    for output in outputs:
        output.set_node(node)
    if matrix is None:
        return outputs
    return product.product(matrix, outputs, 3, 3, 3)
