import os
import torch
import ttnn

from blinkmimic import resident_ops as d, resident_product as product
from blinkmimic.resident_model import upload

ctx = d.context()
ctx.open_device(mesh_shape=[1,1],device_ids=[0])
rng = torch.Generator().manual_seed(243)
try:
    for batch, groups, width in ((1280,1,1),(1024,6,32)):
        shape=(1,groups,batch,width)
        xs = [torch.randn(shape,generator=rng) for _ in range(21)]
        existing = [torch.randn(shape,generator=rng) if i%3!=0 else None for i in range(21)]
        seeds = [torch.randn(shape,generator=rng) for _ in range(12)]
        cases=[]
        for enabled in ("0","1"):
            os.environ["BLINKMIMIC_FUSED_PRODUCT_ACCUMULATION"]=enabled
            dev=ctx.get_device()
            def put(x):
                return ttnn.from_torch(x,device=dev,layout=ttnn.TILE_LAYOUT,dtype=ttnn.float32)
            fields=[d.leaf(put(x)) for x in xs]
            for i, (field, grad) in enumerate(zip(fields,existing,strict=True)):
                field.set_requires_grad(i % 5 != 0)
                if grad is not None and field.get_requires_grad():
                    field.set_grad(put(grad))
            lhs=(*fields[:8],fields[1])
            outputs=product.product(lhs, fields[9:],3,3,4)
            total=d.cat(*outputs)
            total.set_grad(put(torch.cat(seeds,dim=3)))
            total.backward()
            cases.append([ttnn.to_torch(x.get_grad()) for i,x in enumerate(fields)
                          if i != 8 and x.get_requires_grad() and x.is_grad_initialized()])
            ctx.reset_graph()
        for a,b in zip(*cases,strict=True):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        print("exact product adjoints and accumulation",shape,flush=True)
finally:
    ctx.close_device()
