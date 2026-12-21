"""Verify trace replay with changing data and optimizer updates."""

from contextlib import nullcontext
import argparse
import copy
import json
from statistics import median
from time import perf_counter

import torch
import torch.nn as nn

from blinkmimic.blackhole import mlp_backend
from blinkmimic import networks


def step(model, x, g):
    output = networks.run_mlp(model, x)
    return output.detach(), torch.autograd.grad(output, (x, *model.parameters()), g)


def error(actual, expected):
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-8))


def exercise(spec, backend, trials, repeats):
    model = copy.deepcopy(spec)
    validation = []
    times = []
    context = mlp_backend(backend) if backend != "none" else nullcontext()
    with context as execution:
        for x, g in trials:
            validation.append(step(model, x, g))
            with torch.no_grad():
                # Deliberately change captured weights between replays.
                model[0].weight.add_(0.002 * torch.sign(model[0].weight))
        for i in range(repeats):
            x, g = trials[i % len(trials)]
            start = perf_counter()
            step(model, x, g)
            times.append(perf_counter() - start)
        counters = {"captures": getattr(execution, "trace_captures", 0),
                    "replays": getattr(execution, "trace_replays", 0)}
    return validation, median(times) * 1000, counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    torch.manual_seed(920)
    for label, dimensions, hidden, norm in (
        ("world", (133, 70), [1024] * 3, True),
        ("encoder", (730, 32), [2048, 1024, 512, 256], False),
        ("decoder", (1052, 29), [2048, 1024, 512, 256], False),
        ("critic", (871, 1), [256, 128], False),
    ):
        din, dout = dimensions
        model = networks.mlp(din, hidden, dout, act=nn.SiLU if norm else nn.ELU, layer_norm=norm)
        trials = [(torch.randn(256, din, requires_grad=True), torch.randn(256, dout)) for _ in range(4)]
        reference, control_ms, _ = exercise(model, "torch", trials, args.repeats)
        actual, device_ms, counters = exercise(model, "blackhole", trials, args.repeats)
        max_output_error, max_gradient_error = 0.0, 0.0
        for (y, g), (expected_y, expected_g) in zip(actual, reference, strict=True):
            max_output_error = max(max_output_error, error(y, expected_y))
            max_gradient_error = max(max_gradient_error, *(error(a, e) for a, e in zip(g, expected_g, strict=True)))
        print(json.dumps({"mlp": label, "max_output_error": max_output_error, "max_gradient_error": max_gradient_error,
                          "torch_ms": control_ms, "blackhole_ms": device_ms, **counters}), flush=True)
        assert max(max_output_error, max_gradient_error) < 0.025, label


if __name__ == "__main__":
    main()
