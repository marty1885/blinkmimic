"""Check device Muon's Newton-Schulz update against Torch BF16."""

import json
from statistics import median
from time import perf_counter

import torch
from torch.optim._muon import _zeropower_via_newtonschulz

from blinkmimic.blackhole import mlp_backend
from blinkmimic.blackhole_muon import BlackholeMuon


def evaluate(op, gradients, coefficients):
    results, durations = [], []
    for gradient in gradients:
        start = perf_counter()
        results.append(op(gradient, coefficients, 5, 1e-7).float())
        durations.append(perf_counter() - start)
    return results, median(durations[2:]) * 1000


def main():
    torch.manual_seed(99)
    coeff = (3.4445, -4.7750, 2.0315)
    with mlp_backend("blackhole") as backend:
        method = BlackholeMuon(backend)
        try:
            for h, w in ((1024, 1024), (1024, 2048), (1024, 512), (512, 256)):
                gradients = [torch.randn(h, w) for _ in range(8)]
                expected, torch_ms = evaluate(_zeropower_via_newtonschulz, gradients, coeff)
                actual, bh_ms = evaluate(method, gradients, coeff)
                error = max(float((a - b).norm() / b.norm()) for a, b in zip(actual, expected, strict=True))
                print(json.dumps({"shape": [h, w], "torch_ms": torch_ms, "blackhole_ms": bh_ms,
                                  "max_relative_error": error}), flush=True)
                assert error < 0.06
        finally:
            method.release()


if __name__ == "__main__":
    main()
