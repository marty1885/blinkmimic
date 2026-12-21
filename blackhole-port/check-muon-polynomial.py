"""Check the BF16 Muon polynomial and five orthogonalization iterations on Blackhole."""

import os

import torch
import ttnn

from blinkmimic import resident_heading, resident_ops as d
from blinkmimic.resident_update import MuonAdam

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
device = ctx.get_device()
torch.manual_seed(39)
try:
    for rows, cols in ((32, 32), (512, 256), (256, 1024), (18, 512)):
        shape = (1, 1, rows, cols)

        def tensor():
            return ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

        a, b = tensor(), tensor()
        for correction in (False, True):
            out, = resident_heading.run_tiles(
                (a, b), 1, "resident_muon_polynomial.cpp", (int(correction),),
                dtype=ttnn.bfloat16, unpack_sfpu=True, scratch=((8, 2),),
            )
            left = ttnn.multiply(a, -4.7750 if correction else 3.4445)
            right = ttnn.multiply(b, 2.0315) if correction else b
            expected = ttnn.to_torch(ttnn.add(left, right))
            got = ttnn.to_torch(out)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        os.environ["BLINKMIMIC_MUON_ROUNDED_POLYNOMIAL"] = "0"
        reference = ttnn.to_torch(MuonAdam.orthogonalize(a))
        os.environ["BLINKMIMIC_MUON_ROUNDED_POLYNOMIAL"] = "1"
        out = ttnn.to_torch(MuonAdam.orthogonalize(a))
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
        print(f"Muon {rows} × {cols} matched exactly", flush=True)
finally:
    ctx.close_device()
