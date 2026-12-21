"""Check the two decoder history layouts and the checkpoint column mapping."""

import torch
import ttnn

from blinkmimic import resident_history as history, resident_ops as d


def upload(value, dtype):
    return ttnn.from_torch(value, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def assert_equal(actual, expected):
    torch.testing.assert_close(ttnn.to_torch(actual), expected, atol=0, rtol=0)


ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
device = ctx.get_device()
rng = torch.Generator().manual_seed(918)
permutation = torch.tensor(history.column_permutation())
try:
    for rows in (256, 1024, 1280, 2048, 4096):
        inputs = [torch.randn((1, 1, rows, width), generator=rng).bfloat16() for width in history.WIDTHS]
        values = tuple(upload(value, ttnn.bfloat16) for value in inputs)
        permuted = torch.cat(inputs, dim=-1).index_select(-1, permutation)
        packed, = history.run(values, tile_aligned=True)
        assert_equal(packed, permuted)
        for actual, expected in zip(history.run((packed,), reverse=True, tile_aligned=True), inputs, strict=True):
            assert_equal(actual, expected)

    for dtype, torch_dtype in ((ttnn.float32, torch.float32), (ttnn.bfloat16, torch.bfloat16)):
        canonical = torch.randn((1, 1, 2048, history.PACKED), generator=rng).to(torch_dtype)
        value = upload(canonical, dtype)
        aligned = history.remap_weight(value, to_aligned=True)
        assert_equal(aligned, canonical.index_select(-1, permutation))
        assert_equal(history.remap_weight(aligned, to_aligned=False), canonical)
finally:
    ctx.close_device()
