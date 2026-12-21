"""Check the fused 29 × 256 decoder input adjoint and ELU slope."""

import os
import torch
import ttnn
from blinkmimic import resident_decoder_elu as native, resident_ops as d

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
device = ctx.get_device()
rng = torch.Generator().manual_seed(57)
os.environ["BLINKMIMIC_DECODER_ELU_DX"] = "1"
cfg = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
grid = device.compute_with_storage_grid_size()

def upload(rows, cols, activated=False):
    x = torch.randn((1, 1, rows, cols), generator=rng)
    if activated:
        x = torch.nn.functional.elu(x)
    return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

try:
    for inner, cols in ((29, 256),):
        x, weight, act = upload(1280, inner), upload(inner, cols), upload(1280, cols, True)
        scratch = ttnn.empty_like(act, memory_config=ttnn.L1_MEMORY_CONFIG)
        reference, result = ttnn.empty_like(act), ttnn.empty_like(act)

        def stock():
            grad = ttnn.matmul(x, weight, core_grid=ttnn.CoreGrid(x=grid.x, y=grid.y), dtype=ttnn.bfloat16,
                               optional_output_tensor=scratch, compute_kernel_config=cfg,
                               memory_config=ttnn.L1_MEMORY_CONFIG)
            return d.fused_elu_adjoint(grad, act, reference)

        assert native.supported(x, weight, act, result)
        assert stock() is not None
        native.run(x, weight, act, result)
        expected, actual = (ttnn.to_torch(t).float() for t in (reference,result))
        rel = float((actual - expected).norm() / expected.norm())
        print(f"Fused decoder tail gradient relative L2 error {rel:.6f}", flush=True)
        assert rel < 0.002
finally:
    ctx.close_device()
