import torch
import ttnn
from blinkmimic import resident_ops as d, resident_adam
from blinkmimic.resident_model import upload

ctx = d.context()
ctx.open_device(mesh_shape=[1,1], device_ids=[0])
rng=torch.Generator().manual_seed(349)
try:
    beta1,beta2=.9,.999
    shapes=((1024,1024),(1,1024),(256,29),(1,1))
    baseline=[]
    native=[]
    for shape in shapes:
        src = torch.randn(shape,generator=rng) / 10
        z = torch.zeros(shape)
        baseline.append(tuple(d.raw(upload(t)) for t in (src,z,z)))
        native.append(tuple(d.raw(upload(t)) for t in (src,z,z)))
    for i in range(12):
        tim=i+1
        correction=(1-beta2**tim)**.5
        rate=d.raw(upload(torch.tensor([[correction * 5e-5/(1-beta1**tim)]])))
        eps=d.raw(upload(torch.tensor([[correction*1e-8]])))
        entries=[]
        for shape,(w,m,v),(nw,nm,nv) in zip(shapes,baseline,native,strict=True):
            x=torch.randn(shape,generator=rng) / 3
            x[:,::7]=0  # include zero second moments and epsilon-only denominators
            g=d.raw(upload(x))
            ttnn.add(ttnn.multiply(m,beta1),ttnn.multiply(g,1-beta1),output_tensor=m)
            ttnn.add(ttnn.multiply(v,beta2),ttnn.multiply(ttnn.square(g),1-beta2),output_tensor=v)
            recip=ttnn.reciprocal(ttnn.add(ttnn.sqrt(v),eps))
            ttnn.subtract(w,ttnn.multiply(ttnn.multiply(m,recip),rate),output_tensor=w)
            entries.append((nw,g,nm,nv))
        assert all(resident_adam.supported(entry) for entry in entries)
        resident_adam.step(entries,rate,eps,beta1,beta2)
    for shape, refs, actuals in zip(shapes,baseline,native,strict=True):
        for k,expected,actual in zip(('weight','m','v'),refs,actuals,strict=True):
            a,b=ttnn.to_torch(actual),ttnn.to_torch(expected)
            print(shape,k,float((a-b).abs().max()),flush=True)
            torch.testing.assert_close(a,b,atol=3e-7,rtol=3e-6)
    print("native Adam forward parity through 12 updates",flush=True)
finally:
    ctx.close_device()
