import torch
import ttnn

from blinkmimic import resident_ops as d
from blinkmimic.resident_model import upload
from blinkmimic.resident_reference_body import pack

ctx = d.context()
ctx.open_device(mesh_shape=[1,1],device_ids=[0])
try:
    gen = torch.Generator().manual_seed(81)
    for rows in (1024, 40960):
        x = torch.randn(rows, 320, generator=gen)
        expected = x[:, 32:284].T.contiguous().reshape(18, 14, rows // 32, 32)
        value = d.raw(upload(x))
        result = pack(value, 32, 14)
        torch.testing.assert_close(ttnn.to_torch(result), expected, rtol=0, atol=0)
        print(f"packed reference exact at {rows} rows", flush=True)
finally:
    ctx.close_device()
