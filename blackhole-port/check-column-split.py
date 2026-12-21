import os
import torch
import ttnn
from blinkmimic import resident_ops as d
from blinkmimic.resident_model import upload

ctx = d.context()
ctx.open_device(mesh_shape=[1,1],device_ids=[0])
gen = torch.Generator().manual_seed(311)
try:
    os.environ["BLINKMIMIC_NATIVE_COLUMN_SPLIT"] = "1"
    for rows, widths in ((32,(1,1,1)), (1280,(29,29,3,3,29,6)), (2048,(17,32,27,32,12,32))):
        src = torch.randn(rows,sum(widths),generator=gen)
        grad = torch.randn_like(src)
        x = upload(src,trainable=True)
        parts = d.split(x,*widths)
        for part, expected in zip(parts,src.split(widths,dim=1),strict=True):
            torch.testing.assert_close(ttnn.to_torch(d.raw(part)).reshape(rows,-1),expected,atol=0,rtol=0)
        ctx.reset_graph()

        inputs = tuple(upload(piece,trainable=i%3!=1) for i,piece in enumerate(src.split(widths,dim=1)))
        joined = d.cat(*inputs)
        joined.set_grad(d.raw(upload(grad)))
        joined.backward()
        for idx,(part, expected) in enumerate(zip(inputs,grad.split(widths,dim=1),strict=True)):
            if idx%3!=1:
                torch.testing.assert_close(ttnn.to_torch(part.get_grad()).reshape(rows,-1),expected,atol=0,rtol=0)
        ctx.reset_graph()
        print("exact forward and backward", rows,widths,flush=True)
finally:
    ctx.close_device()
