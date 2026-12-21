"""Matmul placement experiments for the G1 learner's tall and narrow projections."""

import os

import ttnn

from . import resident_ops as d


def encoder_2d(value, weight):
    if os.environ.get("BLINKMIMIC_ENCODER_MULTICAST_2D", "0") != "1":
        return False
    if (tuple(value.shape) != (1, 1, 40960, 2048)
            or tuple(weight.shape) != (1, 1, 1024, 2048)):
        return False
    size = value.device().compute_with_storage_grid_size()
    return value.device().arch() == ttnn.Arch.BLACKHOLE and size.x >= 8 and size.y >= 10


def encoder_program(width, activation=None):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(8, 10),
        in0_block_w=8, out_block_h=8, out_block_w=width // 256,
        out_subblock_h=2, out_subblock_w=2,
        per_core_M=128, per_core_N=width // 256,
        transpose_mcast=False, fused_activation=activation, fuse_batch=True,
    )


def configured(x, weight, bias):
    a, w = d.raw(x), d.raw(weight)
    rows, inner, cols = a.shape[2], a.shape[3], w.shape[2]
    tall = os.environ.get("BLINKMIMIC_TALL_LINEAR_PLACEMENT", "0") == "1" and (rows, inner, cols) == (40960, 2048, 1024)
    thin = os.environ.get("BLINKMIMIC_SPLIT_CRITIC_HEAD_GRAD", "0") == "1" and (rows, inner, cols) == (10240, 128, 1)
    multicast_2d = encoder_2d(a, w)
    if not (tall or thin or multicast_2d) or a.device().arch() != ttnn.Arch.BLACKHOLE:
        return None
    if any(value.shape[0] != 1 or value.shape[1] != 1 or value.dtype != ttnn.bfloat16
           or value.layout != ttnn.TILE_LAYOUT or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
           for value in (a, w, d.raw(bias))):
        return None
    device = a.device()
    size = device.compute_with_storage_grid_size()
    if (size.x, size.y) != (11, 10):
        return None
    grid = ttnn.CoreGrid(x=size.x, y=size.y)
    compute = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )

    def tall_plan(width):
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(size.x, size.y), in0_block_w=8,
            out_subblock_h=2, out_subblock_w=2, out_block_h=6, out_block_w=16,
            per_core_M=12, per_core_N=width // 32, fuse_batch=True, fused_activation=None, mcast_in0=False,
        )

    def placement(width):
        if multicast_2d:
            return {"program_config": encoder_program(width)}
        if tall:
            return {"program_config": tall_plan(width)}
        return {"core_grid": grid}

    def forward(value, matrix, offset):
        return ttnn.linear(value, matrix, bias=offset, transpose_b=True,
                           compute_kernel_config=compute, **placement(cols))

    def backward(grad, _output, values, active):
        value, matrix, offset = values
        flat_grad = ttnn.reshape(grad, (rows, cols))
        grad_x, grad_w, grad_b = None, None, None
        if active[1]:
            if thin:
                # Each independent 640-row reduction produces a partial FP32
                # weight gradient. The final sum uses a different reduction tree.
                parts = 16
                partial = ttnn.matmul(
                    ttnn.reshape(grad, (1, parts, rows // parts, cols)),
                    ttnn.reshape(value, (1, parts, rows // parts, inner)),
                    transpose_a=True, dtype=ttnn.float32, compute_kernel_config=compute, core_grid=grid,
                )
                grad_w = ttnn.typecast(ttnn.sum(partial, dim=1, keepdim=True), matrix.dtype)
            else:
                grad_w = ttnn.matmul(flat_grad, ttnn.reshape(value, (rows, inner)),
                                     transpose_a=True, core_grid=grid, compute_kernel_config=compute)
            grad_w = ttnn.reshape(grad_w, matrix.shape)
        if active[0]:
            grad_x = ttnn.matmul(flat_grad, matrix, compute_kernel_config=compute, **placement(inner))
            grad_x = ttnn.reshape(grad_x, value.shape)
        if active[2]:
            grad_b = ttnn.reshape(ttnn.sum(flat_grad, dim=0, keepdim=True, compute_kernel_config=compute), offset.shape)
        return grad_x, grad_w, grad_b

    return d.op(forward, backward, x, weight, bias)


def elu_projection(x, weight, bias):
    a, w, b = map(d.raw, (x, weight, bias))
    if (a.device().arch() != ttnn.Arch.BLACKHOLE or a.shape[2] < 1280 or a.shape[2] % 32
            or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                   or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or t.shape[0] != 1 or t.shape[1] != 1
                   for t in (a, w, b))):
        return None
    try:
        from ._blinkmimic_norm import linear_backward
    except ImportError:
        return None

    size = a.device().compute_with_storage_grid_size()
    grid = ttnn.CoreGrid(x=size.x, y=size.y)
    config = ttnn.init_device_compute_kernel_config(
        a.device().arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    # SELU with unit scale and alpha is ELU. The epilogue observes FP32
    # projection values before the final BF16 pack.
    activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.SELU, 1.0, 1.0)

    multicast_2d = encoder_2d(a, w)
    placement = ({"program_config": encoder_program(w.shape[2], activation)} if multicast_2d
                 else {"core_grid": grid, "activation": activation})

    def forward(value, matrix, offset):
        return ttnn.linear(value, matrix, bias=offset, transpose_b=True, compute_kernel_config=config, **placement)

    def backward(gradient, output, _values, _active):
        activated_gradient = d.fused_elu_adjoint(gradient, output)
        if activated_gradient is None:
            slope = ttnn.where(ttnn.gt(output, 0.0), 1.0, ttnn.add(output, 1.0))
            activated_gradient = ttnn.multiply(gradient, slope)
        # Reuse TTML's projection adjoint, including parameter and bias
        # accumulation order, with the activation gradient as its input.
        incoming = d.leaf(activated_gradient)
        incoming.set_grad(activated_gradient)
        if multicast_2d and _active[0] and activated_gradient.dtype == ttnn.bfloat16:
            grad_x = ttnn.matmul(activated_gradient, w, compute_kernel_config=config,
                                 program_config=encoder_program(a.shape[3]))
            linear_backward(d.leaf(_values[0]), weight, bias, incoming)
            return (grad_x, None, None)
        linear_backward(x, weight, bias, incoming)
        return (None, None, None)

    return d.op(forward, backward, x, weight, bias)
