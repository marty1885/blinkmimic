"""Verify the direct actor history reader and the saved weight-gradient tape."""

import torch
import ttnn

from blinkmimic import resident_history, resident_ops as d
from blinkmimic._blinkmimic_norm import actor_history_projection

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
device = ctx.get_device()
g = torch.Generator().manual_seed(128)

def upload(rows, width, dtype=ttnn.bfloat16):
    return ttnn.from_torch(torch.randn((1, 1, rows, width), generator=g),device=device,
                           dtype=dtype, layout=ttnn.TILE_LAYOUT)

try:
    fields = tuple(upload(1280,width) for width in resident_history.WIDTHS)
    weights = upload(2048,1022,ttnn.bfloat8_b)
    bias = upload(1,2048)
    act = ttnn.UnaryWithParam(ttnn.UnaryOpType.SELU,1.0,1.0)
    plan = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(8,10), in0_block_w=4, out_block_h=4, out_block_w=8,
        out_subblock_h=2, out_subblock_w=2, per_core_M=4, per_core_N=8,
        transpose_mcast=False, fused_activation=act, fuse_batch=True,
    )
    cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                math_approx_mode=False,fp32_dest_acc_en=True,packer_l1_acc=True)
    projected = ttnn.empty((1,1,1280,2048),device=device,dtype=ttnn.bfloat8_b,layout=ttnn.TILE_LAYOUT)
    stock_out = ttnn.empty_like(projected)
    prepared = upload(1280,1022)
    original = ttnn.empty_like(prepared)
    def stock():
        resident_history.run(fields,destination=original,tile_aligned=True)
        ttnn.linear(original,weights,bias=bias,transpose_b=True,program_config=plan,
                    compute_kernel_config=cfg,dtype=ttnn.bfloat8_b,optional_output_tensor=stock_out)

    def fused():
        tail, = resident_history.run(fields,tile_aligned=True,tail_only=True)
        actor_history_projection([*fields,tail],prepared,weights,bias,projected,plan,cfg)

    stock()
    fused()
    tape_ok = torch.equal(ttnn.to_torch(prepared),ttnn.to_torch(original))
    ref,actual = (ttnn.to_torch(ttnn.typecast(t,ttnn.bfloat16)).float() for t in (stock_out,projected))
    assert tape_ok
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    print("Streamed history projection and BF16 input tape matched exactly", flush=True)
finally:
    ctx.close_device()
