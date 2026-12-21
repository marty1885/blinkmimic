"""Check the device ELU adjoint against the standalone BF16 operations."""

import os
from unittest.mock import patch

import torch
import ttml
import ttnn

from blinkmimic import resident_ops as d


def main():
    ctx = d.context()
    ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
    generator = torch.Generator().manual_seed(417)

    def upload(value):
        return ttnn.from_torch(value, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=ctx.get_device())

    try:
        for shape in ((1, 1, 1280, 128), (1, 3, 77, 65)):
            activation = (torch.randn(shape, generator=generator) * 2).bfloat16()
            activation.flatten()[:4] = torch.tensor([-0.51953125, -0.0021820068359375, -0.046142578125, 0.0])
            for upstream in (torch.ones(shape), torch.randn(shape, generator=generator)):
                gradients = []
                for enabled in ("0", "1"):
                    with patch.dict(os.environ, {"BLINKMIMIC_NATIVE_ELU_ADJOINT": enabled}):
                        source = ttml.autograd.create_tensor(upload(activation))
                        result = d.elu(source)
                        result.set_grad(upload(upstream))
                        result.backward()
                        gradients.append(ttnn.to_torch(source.get_grad()))
                        ctx.reset_graph()
                torch.testing.assert_close(*gradients, rtol=0, atol=0)
            print(f"Exact BF16 ELU adjoints for shape {shape}")
    finally:
        ctx.close_device()


if __name__ == "__main__":
    main()
