"""Compare resident critic Adam state with Torch after several real updates."""

import copy
import json
import torch

from blinkmimic.blackhole import mlp_backend
from blinkmimic.blackhole_critic import BlackholeCriticMSE
from blinkmimic.networks import Critic


def relative(a, b):
    return float((a.detach() - b.detach()).norm() / b.detach().norm().clamp_min(1e-8))


def main():
    torch.manual_seed(33)
    reference = Critic(871)
    actual = copy.deepcopy(reference)
    control = torch.optim.Adam(reference.parameters(), lr=4e-4)
    update = torch.optim.Adam(actual.parameters(), lr=4e-4)
    inputs = torch.randn(128, 871)
    target = torch.randn(128)
    minibatches = [torch.randint(128, (h,)) for h in (65, 64, 72, 70)]
    losses = []
    with mlp_backend("torch"):
        for ids in minibatches:
            control.zero_grad(set_to_none=True)
            loss = (reference(inputs[ids]) - target[ids]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
            control.step()
            losses.append(loss.item())
    with mlp_backend("blackhole") as backend:
        critic_mse = BlackholeCriticMSE(backend)
        critic_mse.prepare_optimizer(update)
        cache = critic_mse.prepare(actual, inputs)
        try:
            actual_losses = [critic_mse(actual, ids, target[ids], cache).item() for ids in minibatches]
            critic_mse.adam.export()
            comparisons = list(zip(actual.parameters(), reference.parameters(), strict=True))
            p_error = max(relative(a, b) for a, b in comparisons)
            m_error = max(relative(update.state[a]["exp_avg"], control.state[b]["exp_avg"]) for a, b in comparisons)
            v_error = max(relative(update.state[a]["exp_avg_sq"], control.state[b]["exp_avg_sq"]) for a, b in comparisons)
            d_loss = max(abs(a - b) for a, b in zip(actual_losses, losses, strict=True))
            print(json.dumps({"loss_max_absolute_error": d_loss, "parameter_relative_error": p_error,
                              "momentum_relative_error": m_error, "variance_relative_error": v_error}), flush=True)
            assert d_loss < 0.005 and p_error < 0.005 and max(m_error, v_error) < 0.03
            assert all(update.state[a]["step"].item() == len(minibatches) for a, _ in comparisons)
        finally:
            critic_mse.release()


if __name__ == "__main__":
    main()
