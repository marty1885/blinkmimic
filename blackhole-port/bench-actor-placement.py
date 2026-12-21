"""Compare interleaved and explicit L1 block layouts for the BlinkMimic decoder."""

import json
from time import perf_counter
import os

import torch
import ttnn
from blinkmimic import resident_ops as d
from blinkmimic.resident_trace import Trace

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
device = ctx.get_device()
grid = device.compute_with_storage_grid_size()
full = ttnn.CoreGrid(x=grid.x, y=grid.y)
compute = ttnn.init_device_compute_kernel_config(
    device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
    fp32_dest_acc_en=True, packer_l1_acc=True,
)
state = torch.load("logs/bh-real/full-40/last.pt", map_location="cpu", weights_only=False)["pi"]
batch = 1280
def upload(x):
    return ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=ttnn.bfloat16,
                           layout=ttnn.TILE_LAYOUT, device=device)

def timed(fn):
    reference = ttnn.to_torch(fn()).float()
    def group():
        for _ in range(16):
            fn()
    group()
    trace = Trace(group)
    trace.armed = True
    try:
        trace()
        ttnn.synchronize_device(device)
        start = perf_counter()
        for _ in range(20):
            trace()
        ttnn.synchronize_device(device)
        return reference, (perf_counter() - start) / 320
    finally:
        trace.close()

try:
    rng = torch.Generator().manual_seed(61)
    if os.environ.get("BLINKMIMIC_PLACEMENT_PROBE") == "1":
        width = int(os.environ["BLINKMIMIC_PLACEMENT_WIDTH"])
        inner = 1024 if width == 1024 else 256
        x = upload(torch.randn((batch, inner), generator=rng))
        w = upload(torch.randn((width, inner), generator=rng))
        ttnn.linear(x, w, core_grid=full, transpose_b=True, compute_kernel_config=compute)
        ttnn.synchronize_device(device)
    else:
        cols, rows = full.x, full.y
        input = upload(torch.randn((batch, 2048), generator=rng))
        layers = [(upload(state[f"dec.{i}.weight"]), upload(state[f"dec.{i}.bias"].reshape(1, -1)))
                  for i in (2, 4, 6)]
        def stock():
            x = input
            for w, bias in layers:
                memory = ttnn.L1_MEMORY_CONFIG if batch * w.shape[2] * 2 <= 2 * 1024 * 1024 else ttnn.DRAM_MEMORY_CONFIG
                x = ttnn.linear(x, w, bias=bias, transpose_b=True, core_grid=full,
                                compute_kernel_config=compute, dtype=ttnn.bfloat16, memory_config=memory)
                x = ttnn.elu(x, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            return x

        fused = os.environ.get("BLINKMIMIC_PLACEMENT_FUSE") == "1"
        baseline, sec = timed(stock)
        print(json.dumps({"mode": "stock", "grid": [cols, rows], "us": sec * 1e6, "relative_l2": 0.0}), flush=True)

        for gx, gy in ((8, 10), (8, 8)):
            shard_grid = ttnn.CoreGrid(x=gx, y=gy)
            def memory(width):
                return ttnn.create_sharded_memory_config(
                    [1, 1, batch, width], shard_grid, ttnn.ShardStrategy.BLOCK,
                    ttnn.ShardOrientation.ROW_MAJOR)
            sharded_input = ttnn.to_memory_config(input, memory(2048))
            config = []
            for w, bias in layers:
                width, inner = w.shape[2], w.shape[3]
                m, n = batch // 32 // gy, width // 32 // gx
                sub_w = min(n, 4)
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=(gx, gy), in0_block_w=inner // 32 // gx,
                    out_subblock_h=1, out_subblock_w=sub_w, per_core_M=m, per_core_N=n,
                    transpose_mcast=False,
                    fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.ELU, 1.0) if fused else None,
                    fuse_batch=True,
                )
                config.append((w, bias, pc, memory(width)))
            def placed(x, save_tape=False):
                tape = []
                for w, bias, pc, mem in config:
                    x = ttnn.linear(x, w, bias=bias, transpose_b=True, program_config=pc,
                                    compute_kernel_config=compute, dtype=ttnn.bfloat16,
                                    memory_config=mem)
                    if not fused:
                        x = ttnn.elu(x, memory_config=mem)
                    if save_tape:
                        tape.append(ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG))
                return tape[-1] if tape else x

            def output(x):
                return ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)

            for name, fn in (
                ("resident", lambda: placed(sharded_input)),
                ("with_boundary", lambda: output(placed(ttnn.to_memory_config(input, memory(2048))))),
                ("with_tape", lambda: placed(ttnn.to_memory_config(input, memory(2048)), save_tape=True)),
            ):
                actual, latency = timed(fn)
                err = ((actual - baseline).norm() / baseline.norm()).item()
                print(json.dumps({"mode": name, "grid": [gx, gy], "us": latency * 1e6,
                                  "relative_l2": err}), flush=True)
finally:
    ctx.close_device()
