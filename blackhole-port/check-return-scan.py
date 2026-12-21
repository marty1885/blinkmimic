"""Check packed return scans and their gradients against the original objective."""

import torch

from blinkmimic import resident_ops as d
from blinkmimic import resident_return_scan as scan
from blinkmimic.resident_model import upload


def check(batch, horizon, gamma, lam):
    rng = torch.Generator().manual_seed(987 + horizon)
    rewards = torch.randn((horizon, batch), generator=rng).requires_grad_()
    survival = torch.rand((horizon, batch), generator=rng)
    survival[:, : batch // 2] = 0.98 + 0.02 * survival[:, : batch // 2]
    survival[horizon // 2, ::16] = 0.0
    survival.requires_grad_()
    values = torch.randn((horizon + 1, batch), generator=rng)
    bootstrap = values[-1].clone().requires_grad_()
    covector = torch.randn((batch,), generator=rng)
    objective, mass = rewards[0], survival[0]
    for step in range(1, horizon):
        objective = objective + (mass * rewards[step]) * gamma**step
        mass = mass * survival[step]
    objective = objective + (mass * bootstrap) * gamma**horizon
    (objective * covector).sum().backward()

    def device(value, *, grad=False):
        return upload(value.detach().reshape(-1, 1).numpy(), trainable=grad)

    r, s, v = (device(value, grad=True) for value in (rewards, survival, bootstrap))
    assert scan.supported(r, s, v, batch, horizon)
    actual = scan.actor_objective(r, s, v, batch, horizon, gamma)
    d.sum_dim(d.mul(actual, device(covector)), [2, 3]).backward()
    actual_critic = scan.critic_targets(device(values), r, s, batch, horizon, gamma, lam)
    target = values[-1]
    expected_critic = []
    for step in reversed(range(horizon)):
        target = rewards[step] + survival[step] * ((1.0 - lam) * values[step + 1] + lam * target) * gamma
        expected_critic.append(target)
    expected_critic = torch.stack(expected_critic[::-1])

    candidates = (d.raw(actual), r.get_grad(), s.get_grad(), v.get_grad(), d.raw(actual_critic))
    refs = (objective, rewards.grad, survival.grad, bootstrap.grad, expected_critic)
    for name, candidate, ref in zip(("objective", "reward gradient", "survival gradient", "bootstrap gradient",
                                    "critic targets"), candidates, refs, strict=True):
        check_value = candidate.to_torch().reshape_as(ref)
        torch.testing.assert_close(check_value, ref, atol=2e-5, rtol=2e-5)
        print(batch, horizon, gamma, name, "max absolute error", float((check_value - ref.detach()).abs().max()))


ctx = d.context()
ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
try:
    for params in ((64, 1, 0.97, 0.95), (1280, 32, 0.97, 0.95), (1280, 32, 1.0, 1.0), (32, 4, 0.0, 0.0)):
        check(*params)
        ctx.reset_graph()
finally:
    ctx.reset_graph()
    ctx.close_device()
