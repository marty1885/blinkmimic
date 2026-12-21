"""Check the combined critic loss and backward against Torch BF16."""

import copy
import json
import os

import torch

from blinkmimic.blackhole import mlp_backend
from blinkmimic.blackhole_critic import BlackholeCriticMSE
from blinkmimic.networks import Critic


def main():
    torch.manual_seed(10)
    control = Critic(871)
    actual = copy.deepcopy(control)
    steps = [(torch.randn(h, 871), torch.randn(h)) for h in (64, 79, 64, 79)]
    compare = []
    opt = torch.optim.Adam(control.parameters(), lr=4e-4)
    with mlp_backend("torch"):
        for x, target in steps:
            opt.zero_grad(set_to_none=True)
            loss = (control(x) - target).square().mean()
            loss.backward()
            compare.append((loss.item(), [p.grad.detach().clone() for p in control.parameters()]))
            opt.step()
    opt = torch.optim.Adam(actual.parameters(), lr=4e-4)
    with mlp_backend("blackhole") as backend:
        critic_mse = BlackholeCriticMSE(backend)
        try:
            for (x, target), (expected_loss, expected_gradient) in zip(steps, compare, strict=True):
                opt.zero_grad(set_to_none=True)
                if os.environ.get("BLINKMIMIC_TEST_CRITIC_CACHE") == "1":
                    cached = critic_mse.prepare(actual, x.flip(0))
                    idx = torch.arange(x.shape[0] - 1, -1, -1)
                    loss = critic_mse(actual, idx, target, cached)
                else:
                    loss = critic_mse(actual, x, target)
                bound = max(float((p.grad - g).norm() / g.norm().clamp_min(1e-8))
                            for p, g in zip(actual.parameters(), expected_gradient, strict=True))
                report = {"input_rows": x.shape[0], "torch_loss": expected_loss, "blackhole_loss": loss.item(),
                          "worst_relative_gradient_error": bound}
                print(json.dumps(report), flush=True)
                assert abs(loss.item() - expected_loss) < 0.005 and bound < 0.035
                opt.step()
        finally:
            critic_mse.release()


if __name__ == "__main__":
    main()
