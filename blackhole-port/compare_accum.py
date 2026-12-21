"""Check gradients accumulated across eight invocations against Torch BF16."""

from contextlib import nullcontext
import copy
import json
from time import perf_counter

import torch
import torch.nn as nn

from blinkmimic.blackhole import mlp_backend
from blinkmimic import networks


def run(backend, model, trial):
    model = copy.deepcopy(model)
    xs = [x.detach().clone().requires_grad_() for x, _ in trial]
    start = perf_counter()
    with mlp_backend(backend) as execution:
        ctx = execution.gradient_batch() if execution is not None else nullcontext()
        with ctx:
            loss = sum((networks.run_mlp(model, x) * g).mean() for x, (_, g) in zip(xs, trial, strict=True))
            loss.backward()
        transfer = {} if execution is None else {
            "contributions": execution.grad_contributions,
            "downloads": execution.grad_downloads,
            "flush_ms": execution.grad_flush_ns / 1e6,
        }
    return loss.item(), [x.grad for x in xs], [p.grad for p in model.parameters()], transfer, perf_counter() - start


def max_error(actual, expected):
    return max(float((a - b).norm() / b.norm().clamp_min(1e-8)) for a, b in zip(actual, expected, strict=True))


def main():
    torch.manual_seed(2)
    network = networks.mlp(133, [1024] * 3, 70, act=nn.SiLU, layer_norm=True)
    trial = [(torch.randn(96, 133), torch.randn(96, 70)) for _ in range(8)]
    loss0, gx0, gp0, _, _ = run("torch", network, trial)
    loss, gx, gp, transfer, elapsed = run("blackhole", network, trial)
    report = {"torch_loss": loss0, "blackhole_loss": loss, "worst_input_gradient": max_error(gx, gx0),
              "worst_parameter_gradient": max_error(gp, gp0), "test_elapsed_s": elapsed, **transfer}
    print(json.dumps(report), flush=True)
    assert report["worst_input_gradient"] < 0.025 and report["worst_parameter_gradient"] < 0.025
    assert transfer["downloads"] == len(gp) and transfer["contributions"] == 8 * len(gp)


if __name__ == "__main__":
    main()
