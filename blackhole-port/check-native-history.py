import torch
import ttnn
from blinkmimic import resident_history as hist, resident_ops as d
from blinkmimic.resident_model import upload

ctx = d.context()
ctx.open_device(mesh_shape=[1,1], device_ids=[0])
rng = torch.Generator().manual_seed(901)
try:
    for batch in (32, 1280):
        fields = tuple(torch.randn(batch, w, generator=rng).to(torch.bfloat16) for w in hist.WIDTHS)
        nodes = tuple(upload(x.to(torch.float32), ttnn.bfloat16, trainable=i % 3 != 2) for i,x in enumerate(fields))
        packed = hist.assemble(nodes)
        actual = ttnn.to_torch(d.raw(packed)).reshape(batch,-1)
        expected = torch.cat(fields, dim=1)
        if not torch.equal(actual, expected):
            print("forward mismatched columns", (actual != expected).any(dim=0).nonzero().ravel().tolist(), flush=True)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        seed = torch.randn(batch, hist.PACKED, generator=rng).to(torch.bfloat16)
        packed.set_grad(d.raw(upload(seed.to(torch.float32), ttnn.bfloat16)))
        packed.backward()
        for node, grad in zip(nodes,seed.split(hist.WIDTHS, dim=1),strict=True):
            if node.get_requires_grad():
                torch.testing.assert_close(ttnn.to_torch(node.get_grad()).reshape(batch,-1),grad,atol=0,rtol=0)
        print("exact native history and gradient",batch,flush=True)
        ctx.reset_graph()
finally:
    ctx.close_device()
