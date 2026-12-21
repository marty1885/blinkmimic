import torch
import ttnn
from blinkmimic import resident_ops as d, resident_feature_concat as concat
from blinkmimic.resident_model import upload

ctx=d.context()
ctx.open_device(mesh_shape=[1,1],device_ids=[0])
try:
    rng=torch.Generator().manual_seed(971)
    for rows,widths in ((1280,(1,1,1,1,1,1)),(1280,(29,29,3,3,29,6)),
                        (2048,(71,29,33)),(1280,(64,3,29,1,15,7))):
        x=tuple(torch.randn(rows,w,generator=rng) for w in widths)
        out=concat.execute(tuple(d.raw(upload(t)) for t in x))
        assert out is not None
        torch.testing.assert_close(ttnn.to_torch(out).reshape(rows,-1),torch.cat(x,dim=1),rtol=0,atol=0)
        print("feature concat exact",rows,widths,flush=True)
finally:
    ctx.close_device()
