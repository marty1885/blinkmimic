import torch
import ttnn

from blinkmimic import resident_ops as d
from blinkmimic.resident_delta import supported, unpack
from blinkmimic.resident_model import upload

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
try:
    rng = torch.Generator().manual_seed(301)
    for batch in (32, 1280, 2048):
        x = torch.randn(batch, 70, generator=rng)
        ref = torch.randn(batch, 70, generator=rng)
        delta = upload(x, trainable=True)
        assert supported(d.raw(delta))
        fields = unpack(delta)
        actual = torch.cat([ttnn.to_torch(d.raw(f)).reshape(batch, -1) for f in fields], -1)
        torch.testing.assert_close(actual, x, atol=0, rtol=0)
        y = d.cat(*fields)
        y.set_grad(d.raw(upload(ref)))
        y.backward()
        actual = ttnn.to_torch(delta.get_grad()).reshape(batch, -1)
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        print(f"packed delta forward and backward exact at {batch}", flush=True)
        ctx.reset_graph()

        a, b = 0.0075, 0.0125
        x.requires_grad_()
        q = torch.randn(batch, 29, generator=rng, requires_grad=True)
        qd = torch.randn(batch, 29, generator=rng, requires_grad=True)
        rate = qd + x[:, 41:]
        pos = q + (x[:, 12:41] + (a * qd + b * rate))
        expected = torch.cat((x[:, :12], pos, rate), dim=1)
        expected.backward(ref)

        inputs = tuple(upload(t.detach(), trainable=True) for t in (x, q, qd))
        fields = unpack(inputs[0], inputs[1:], constants=(a, b))
        y = d.cat(*fields)
        torch.testing.assert_close(ttnn.to_torch(d.raw(y)).reshape(batch, -1), expected.detach(),
                                   atol=2e-7, rtol=2e-6)
        y.set_grad(d.raw(upload(ref)))
        y.backward()
        for actual, target in zip(inputs, (x.grad, q.grad, qd.grad), strict=True):
            torch.testing.assert_close(ttnn.to_torch(actual.get_grad()).reshape(batch, -1), target,
                                       atol=2e-7, rtol=2e-6)
        print(f"fused joint integration forward and backward match at {batch}", flush=True)
        ctx.reset_graph()
finally:
    ctx.close_device()
