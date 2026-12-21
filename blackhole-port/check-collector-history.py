"""Check fused collector history reset, shift, and decoder input against Torch."""

import torch
import ttnn

from blinkmimic import resident_collect_history, resident_collect_normalize, resident_ops as d


def main():
    ctx = d.context()
    ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
    rng = torch.Generator().manual_seed(191)

    def rand(shape):
        return torch.randn(shape, generator=rng)

    def put(value):
        return ttnn.from_torch(value, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=ctx.get_device())

    try:
        for rows in (1024, 4096):
            history = rand((1, 1, rows, 990))
            placed = put(history)
            latent = rand((1, 1, rows, 32))
            mean = rand((1, 1, 1, 99))
            inverse = rand((1, 1, 1, 99))
            for _ in range(3):
                observations = rand((1, 1, rows, 128))
                fresh = torch.rand((1, 1, rows, 1), generator=rng) < 0.3
                observations[..., 99:100] = fresh.float()
                obs = observations[..., :99]
                prefix = torch.where(fresh, obs.repeat(1, 1, 1, 9), history[..., 99:])
                history = torch.cat((prefix, obs), dim=3)
                resident_collect_history.advance(put(observations), placed)
                torch.testing.assert_close(ttnn.to_torch(placed), history, rtol=0, atol=0)
                normalized = ((field - mean) * inverse for field in history.split(99, dim=3))
                expected = torch.cat((latent, *normalized), dim=3)
                actual = resident_collect_normalize.assemble(put(latent), placed, put(mean), put(inverse))
                torch.testing.assert_close(ttnn.to_torch(actual), expected, rtol=0, atol=0)
            print(f"Exact history and decoder input for {rows} worlds", flush=True)
    finally:
        ctx.close_device()


if __name__ == "__main__":
    main()
