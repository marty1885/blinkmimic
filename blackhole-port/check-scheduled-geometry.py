import os

import torch
import ttnn

from blinkmimic import resident_heading, resident_product
from blinkmimic import resident_ops as d
from blinkmimic.resident_model import upload
from blinkmimic.resident_task import Task

ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
gen = torch.Generator().manual_seed(7)

def get(value):
    return ttnn.to_torch(value).reshape(-1)

def product_test(rows, cols):
    batch = 1280
    shape_a, shape_b = (rows, 3), (3, cols)
    a = torch.randn((*shape_a, batch), generator=gen)
    b = torch.randn((*shape_b, batch), generator=gen)

    def run(flag):
        os.environ["BLINKMIMIC_PRODUCT_ROW_SCHEDULE"] = flag
        x, y = [tuple(upload(v.numpy().reshape(batch, 1), trainable=True) for v in t.reshape(-1, batch)) for t in (a, b)]
        out = resident_product.product(x, y, rows, 3, cols)
        d.mean(d.cat(*out)).backward()
        result = [get(d.raw(o)) for o in out]
        result.extend(get(o.get_grad()) for o in (*x, *y))
        ctx.reset_graph()
        return torch.stack(result)

    v0, v1 = run("0"), run("1")
    torch.testing.assert_close(v1, v0, rtol=0, atol=0)
    print("bit exact", rows, 3, cols, flush=True)

def check_shared_frame():
    batch = 1280
    r = torch.randn((batch, 3, 3), generator=gen).requires_grad_()
    v = torch.randn((batch, 3), generator=gen).requires_grad_()
    w = torch.randn((batch, 3), generator=gen).requires_grad_()
    ref = torch.randn((batch, 3, 3), generator=gen)
    joined = torch.cat((v.unsqueeze(-1), w.unsqueeze(-1), ref[:, :, :2]), dim=-1)
    rotated = r.transpose(-1, -2) @ joined
    expected = torch.cat((rotated[:, :, 0], rotated[:, :, 1], rotated[:, :, 2:].reshape(batch, -1)), dim=-1)
    cotangent = torch.randn(expected.shape, generator=gen)
    (expected * cotangent).sum().backward()

    def fields(value, track):
        return tuple(upload(value[:, i, j].detach().numpy().reshape(batch, 1), trainable=track)
                     for i in range(3) for j in range(3))

    rt = fields(r, True)
    vt, wt = (upload(x.detach().numpy(), trainable=True) for x in (v, w))
    velocity, relative = Task.observation_frame((None, rt, vt, wt, None, None), fields(ref, False))
    packed = d.cat(*velocity, relative)
    d.sum_dim(d.mul(packed, upload(cotangent.numpy())), [2, 3]).backward()
    torch.testing.assert_close(get(d.raw(packed)).reshape_as(expected), expected.detach(), rtol=2e-5, atol=2e-5)
    for actual, want in ((vt.get_grad(), v.grad), (wt.get_grad(), w.grad)):
        torch.testing.assert_close(get(actual).reshape_as(want), want, rtol=2e-5, atol=2e-5)
    for index, actual in enumerate(rt):
        torch.testing.assert_close(get(actual.get_grad()), r.grad[:, index // 3, index % 3],
                                   rtol=2e-5, atol=2e-5)
    ctx.reset_graph()
    print("shared body-frame outputs and active adjoints passed", flush=True)


try:
    for rows, cols in ((3, 3), (3, 2), (3, 4)):
        product_test(rows, cols)
    check_shared_frame()
    a = torch.randn(1280, generator=gen)
    b = torch.randn(1280, generator=gen)
    a[:32] *= 1e-7
    b[:32] *= 1e-7
    a, b = (v.requires_grad_() for v in (a, b))
    y = torch.rsqrt(a.square() + b.square() + 1e-9)
    ref = (a*y, b*y)
    g = torch.randn((2, 1280), generator=gen)
    (ref[0].dot(g[0]) + ref[1].dot(g[1])).backward()
    x, y = (upload(v.detach().numpy().reshape(-1, 1), trainable=True) for v in (a,b))
    c, s = resident_heading.normalize(x,y)
    loss = d.add(d.sum_dim(d.mul(c,upload(g[0].numpy().reshape(-1,1))),2),
                 d.sum_dim(d.mul(s,upload(g[1].numpy().reshape(-1,1))),2))
    loss.backward()
    for actual, expected in ((d.raw(c), ref[0]),(d.raw(s), ref[1]),(x.get_grad(),a.grad),(y.get_grad(),b.grad)):
        got, want = get(actual), expected.detach()
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5)
        print("heading relative L2", float((got-want).norm()/want.norm()), flush=True)
finally:
    ctx.reset_graph()
    ctx.close_device()
