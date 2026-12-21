import torch
import ttnn
from blinkmimic import resident_ops as d, resident_critic_body

ctx = d.context()
ctx.open_device(mesh_shape=[1,1],device_ids=[0])
try:
    device = ctx.get_device()
    gen = torch.Generator().manual_seed(51)
    for rows in (1024,40960):
        x = torch.randn(1, rows, 14, 3, generator=gen)
        fields = tuple(ttnn.from_torch(x[..., c].permute(0, 2, 1).contiguous().reshape(1,14,rows//32,32),
                                      dtype=ttnn.float32,layout=ttnn.TILE_LAYOUT,device=device)
                       for c in range(3))
        y = resident_critic_body.pack(fields)
        torch.testing.assert_close(ttnn.to_torch(y).reshape(1,rows,14,3),x,rtol=0,atol=0)
        print("exact critic body layout",rows,flush=True)
finally:
    ctx.close_device()
