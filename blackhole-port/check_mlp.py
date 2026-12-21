"""Compare outputs, input gradients and parameter gradients for the three MLP architectures."""

import argparse
import json

import torch
from torch import nn

from blinkmimic.blackhole import mlp_backend
from blinkmimic import networks


def relative_error(actual, expected):
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-8))


def evaluate(mlp, x, upstream):
    output = networks.run_mlp(mlp, x)
    gradients = torch.autograd.grad(output, (x, *mlp.parameters()), upstream)
    return output.detach(), gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("--width", default=128, type=int)
    args = parser.parse_args()
    torch.manual_seed(42)
    width = args.width
    cases = [
        ("world", networks.mlp(121, [width] * 3, 70, act=nn.SiLU, layer_norm=True), (37, 121), 70),
        ("encoder", networks.mlp(730, [2 * width, width, width // 2, 256], 32), (3, 13, 730), 32),
        ("decoder", networks.mlp(1052, [2 * width, width, width // 2, 256], 29), (37, 1052), 29),
        ("critic", networks.mlp(813, [256, 128], 1), (37, 813), 1),
    ]
    trials = []
    with mlp_backend("torch"):
        for name, mlp, shape, out in cases:
            x = torch.randn(*shape, requires_grad=True)
            upstream = torch.randn(*shape[:-1], out)
            trials.append((name, mlp, x, upstream, evaluate(mlp, x, upstream)))

    with mlp_backend("blackhole", args.device) as backend:
        for name, mlp, x, upstream, (expected_y, expected_grads) in trials:
            actual_y, actual_grads = evaluate(mlp, x, upstream)
            errors = [relative_error(a, b) for a, b in zip(actual_grads, expected_grads, strict=True)]
            result = {"mlp": name, "output": relative_error(actual_y, expected_y),
                      "input_gradient": errors[0], "worst_parameter_gradient": max(errors[1:])}
            print(json.dumps(result), flush=True)
            if not all(error < 0.02 for error in [result["output"], *errors]):
                raise AssertionError(f"BF16 parity failure for {name}: {result}")
        assert backend.forward_calls == backend.backward_calls == len(trials)


if __name__ == "__main__":
    main()
