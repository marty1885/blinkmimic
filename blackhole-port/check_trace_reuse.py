"""Check several concurrently live MLP traces and revisit their old shapes."""

import json
import torch

from blinkmimic.blackhole import mlp_backend
from blinkmimic import networks


def test_path(name, models, inputs, probes):
    with mlp_backend(name) as backend:
        def call(model_id, x):
            return networks.run_mlp(models[model_id], x)

        first = call(0, inputs[0])
        second = call(1, inputs[1])
        unusual_batch = call(0, inputs[2])
        repeat = call(0, inputs[0] + 0.03)
        total = sum((y * g).mean() for y, g in zip((first, second, unusual_batch, repeat), probes, strict=True))
        parameters = tuple(p for m in models for p in m.parameters())
        grads = torch.autograd.grad(total, (*inputs, *parameters))
        if backend is not None:
            assert backend.trace_captures >= 6
            assert backend.trace_replays >= 8
        return (first.detach(), second.detach(), unusual_batch.detach(), repeat.detach(), *grads)


def main():
    torch.manual_seed(11)
    models = [networks.mlp(121, [128, 96], 31, layer_norm=True),
              networks.mlp(87, [256, 128], 1)]
    inputs = [torch.randn(37, 121, requires_grad=True), torch.randn(32, 87, requires_grad=True),
              torch.randn(41, 121, requires_grad=True)]
    probes = [torch.randn(h, w) for h, w in ((37, 31), (32, 1), (41, 31), (37, 31))]
    ref = test_path("torch", models, inputs, probes)
    actual = test_path("blackhole", models, inputs, probes)
    worst = max(float((a - b).norm() / b.norm().clamp_min(1e-8)) for a, b in zip(actual, ref, strict=True))
    print(json.dumps({"worst_relative_error": worst}))
    assert worst < 0.025


if __name__ == "__main__":
    main()
