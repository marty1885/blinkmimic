"""Check the FP32 pointwise fusions against their decomposed device operations."""

import torch
import ttnn

from blinkmimic import resident_affine
from blinkmimic import resident_ops as d
from blinkmimic.resident_pointwise_adjoint import sigmoid_adjoint
from blinkmimic.resident_update import critic_squared_error


def check(device):
    rng = torch.Generator().manual_seed(913)

    def random_tensor(rows, width):
        x = torch.randn((1, 1, rows, width), generator=rng)
        return ttnn.from_torch(x, device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

    def equal(expected, actual):
        torch.testing.assert_close(ttnn.to_torch(actual), ttnn.to_torch(expected), rtol=0, atol=0)

    for rows, width in ((1280, 70), (2048, 576), (42240, 517)):
        value = random_tensor(rows, width)
        mean = ttnn.mean(value, dim=2, keepdim=True)
        variance = ttnn.mean(ttnn.square(ttnn.subtract(value, mean)), dim=2, keepdim=True)
        fused_mean, fused_variance = resident_affine.column_stats(value)
        equal(mean, fused_mean)
        equal(variance, fused_variance)

    upstream, activation, old_gradient = (random_tensor(1280, 3) for _ in range(3))
    activation = ttnn.sigmoid(activation)
    target = d.leaf(activation)
    target.set_requires_grad(True)
    expected = ttnn.multiply(upstream, ttnn.multiply(activation, ttnn.rsub(activation, 1.0)))
    actual, accumulated = sigmoid_adjoint(upstream, activation, target)
    assert not accumulated
    equal(expected, actual)
    target.set_grad(old_gradient)
    actual, accumulated = sigmoid_adjoint(upstream, activation, target)
    assert accumulated
    equal(ttnn.add(old_gradient, expected), actual)

    context = d.context()
    for seed_dtype in (ttnn.bfloat16, ttnn.float32):
        error = random_tensor(10240, 1)
        seed = ttnn.full((1, 1, 1, 1), 0.83, device=device, dtype=seed_dtype, layout=ttnn.TILE_LAYOUT)
        metrics = []
        for loss in (lambda x: d.mean(d.square(x)), critic_squared_error):
            target = d.leaf(error)
            target.set_requires_grad(True)
            result = loss(target)
            result.set_grad(seed)
            result.backward()
            metrics.append((d.raw(result), target.get_grad()))
            context.reset_graph()
        for expected, actual in zip(*metrics, strict=True):
            equal(expected, actual)


if __name__ == "__main__":
    context = d.context()
    context.open_device(mesh_shape=[1, 1])
    try:
        check(context.get_device())
        print("Column statistics, sigmoid adjoints, and critic MSE match exactly.")
    finally:
        context.close_device()
