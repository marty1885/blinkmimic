"""Compare the recurrent LayerNorm–SiLU fusion and its input adjoint on device."""

import torch
import ttml
import ttnn

from blinkmimic import resident_norm_silu as native, resident_ops as d
from blinkmimic import resident_silu_layernorm_bw as trainable
from blinkmimic._blinkmimic_norm import backward_into, forward as layernorm_forward

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
device = ctx.get_device()
rng = torch.Generator().manual_seed(320)


def upload(data):
    return ttnn.from_torch(data.bfloat16(), device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)


def values(shape, offset=0.0, scale=1.0):
    return upload(torch.randn(shape, generator=rng) * scale + offset)


def run(x, gamma, beta, incoming, scale=None, scratch=None):
    source = ttml.autograd.create_tensor(x)
    if scale is None:
        norm = ttml.ops.layernorm.layernorm(source, d.leaf(gamma), d.leaf(beta), epsilon=1e-5)
        out = ttml.ops.unary.silu(norm)
    else:
        out = native.apply(source, d.leaf(gamma), d.leaf(beta), scale, scratch)
    # The reusable buffer may hold the adjoint after backward.
    forward = ttnn.to_torch(d.raw(out)).float()
    out.set_grad(incoming)
    out.backward()
    result = forward, ttnn.to_torch(source.get_grad()).float()
    ctx.reset_graph()
    return result


def check_trainable_backward():
    shape = (1, 1, 2048, 1024)
    gamma = values((1, 1, 1, 1024), offset=1.0, scale=0.1)
    beta = values((1, 1, 1, 1024), scale=0.1)
    x, upstream = values(shape), values(shape)
    z, mean, rstd = layernorm_forward(x, gamma, beta, 1e-5)
    dy, = ttnn.silu_bw(upstream, z, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    result = lambda: ttnn.empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    expected = backward_into(x, gamma, mean, rstd, dy, result(), True, True)
    for memory in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        incoming = ttnn.to_memory_config(upstream, memory)
        actual = trainable.launch(x, gamma, mean, rstd, z, incoming, result())
        for label, ref, got in zip(("input", "gamma", "beta"), expected, actual, strict=True):
            ref_t, got_t = (ttnn.to_torch(value).float() for value in (ref, got))
            relative_l2 = float((got_t - ref_t).norm() / ref_t.norm())
            print("trainable LayerNorm–SiLU backward", memory.buffer_type, label, relative_l2, flush=True)
            assert got.dtype == ref.dtype and got.shape == ref.shape
            assert relative_l2 < 0.002


try:
    check_trainable_backward()
    scale = native.constants(device)
    gamma = values((1, 1, 1, 1024), offset=0.75)
    beta = values((1, 1, 1, 1024))
    for rows in (1024, 1280):
        shape = (1, 1, rows, 1024)
        scratch = ttnn.empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                             memory_config=ttnn.L1_MEMORY_CONFIG)
        for offset, spread in ((0.0, 1.0), (1.5, 0.5)):
            x = values(shape, offset=offset, scale=spread)
            grad = values(shape)
            reference = run(x, gamma, beta, grad)
            dram = run(x, gamma, beta, grad, scale)
            l1 = run(x, gamma, beta, grad, scale, scratch)
            for label, ref, actual, reused in zip(("forward", "adjoint"), reference, dram, l1, strict=True):
                relative_l2 = float((actual - ref).norm() / ref.norm())
                print(rows, offset, label, relative_l2, flush=True)
                assert relative_l2 < 0.01
                torch.testing.assert_close(actual, reused, rtol=0, atol=0)
            if rows == 1280:
                args = (scale, gamma, beta, x)
                activated, preact, mean, rstd = native.pair_launch(x, args)
                packed, *_ = native.pair_launch(x, args, output_dtype=ttnn.bfloat8_b)
                adjoint_args = (scale, preact, grad, gamma, rstd, mean, x)
                dx, = native.pair_launch(x, adjoint_args, reverse=True)
                dx8, = native.pair_launch(x, adjoint_args, reverse=True, output_dtype=ttnn.bfloat8_b)
                for label, base, direct in (("forward", activated, packed), ("adjoint", dx, dx8)):
                    reference8 = ttnn.to_torch(ttnn.typecast(base, ttnn.bfloat8_b)).float()
                    actual8 = ttnn.to_torch(direct).float()
                    pack_error = float((actual8 - reference8).norm() / reference8.norm())
                    print(rows, offset, "direct BFP8", label, pack_error, flush=True)
                    assert pack_error < 0.015
finally:
    ctx.close_device()
