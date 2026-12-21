"""Match fused G1 replay ingress against the original device operations."""

import torch
import ttnn

from blinkmimic import resident_ingress, resident_ops as d


def main():
    ctx = d.context()
    ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
    rng = torch.Generator().manual_seed(1428)

    def put(tensor):
        return ttnn.from_torch(tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=ctx.get_device())

    try:
        for rows in (1024, 4096):
            value = torch.randn((1, 1, rows, 256), generator=rng)
            center = put(torch.randn((1, 1, 1, 33), generator=rng))
            scale = put(torch.rand((1, 1, 1, 33), generator=rng) + 0.125)
            raw = put(value)
            replay = put(torch.empty((1, 1, rows, 288)))
            result = resident_ingress.pack(raw, *resident_ingress.constants(center, scale), replay)
            xi = put(value[..., 210:243].contiguous())
            normalized = ttnn.multiply(ttnn.subtract(xi, center), ttnn.reciprocal(scale))
            expected = (ttnn.to_torch(normalized), value[..., :76], value[..., 76:152], value[..., 152:181])
            for got, reference in zip(result, expected, strict=True):
                torch.testing.assert_close(ttnn.to_torch(got), reference, rtol=0, atol=0)
            expected_replay = torch.cat((value[..., :243], expected[0], value[..., 243:244],
                                         torch.zeros((1, 1, rows, 11))), dim=3)
            torch.testing.assert_close(ttnn.to_torch(replay), expected_replay, rtol=0, atol=0)
            print(f"Exact replay and normalizer inputs at {rows} rows", flush=True)
    finally:
        ctx.close_device()


if __name__ == "__main__":
    main()
