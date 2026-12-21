"""Keep the critic's FP32 Adam master parameters and moments on Blackhole."""

from time import perf_counter_ns

import torch
import torch.nn.functional as F
import ttnn

from .blackhole import cast16, cast32
from .blackhole_trace import read, untilize


class BlackholeCriticAdam:
    def __init__(self, backend, optimizer):
        if len(optimizer.param_groups) != 1:
            raise ValueError("Device critic Adam expects one optimizer group")
        self.backend = backend
        self.optimizer = optimizer
        self.group = optimizer.param_groups[0]
        if self.group["weight_decay"] != 0 or self.group["amsgrad"]:
            raise ValueError("Device critic Adam supports the BlinkMimic critic optimizer settings")
        self.states = []
        self.calls = 0
        self.elapsed_ns = 0
        for parameter in self.group["params"]:
            state = optimizer.state.get(parameter, {})
            step = int(state["step"].item()) if "step" in state else 0
            master = self._upload(parameter.detach())
            m = self._upload(state.get("exp_avg", torch.zeros_like(parameter)))
            v = self._upload(state.get("exp_avg_sq", torch.zeros_like(parameter)))
            self.states.append((parameter, master, m, v, step))
            backend.resident_critic[id(parameter)] = cast16(master)

    def _upload(self, x):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        elif x.shape[0] % 32:
            x = F.pad(x, (0, 0, 0, (-x.shape[0]) % 32))
        return self.backend.upload(x, ttnn.float32)

    @torch.no_grad()
    def step(self, gradients):
        start = perf_counter_ns()
        values = [cast32(g) for g in gradients]
        norms = [ttnn.sum(ttnn.square(g), dim=[0, 1], keepdim=True) for g in values]
        norm2 = norms[0]
        for partial in norms[1:]:
            norm2 = ttnn.add(norm2, partial)
        scale = ttnn.clamp(ttnn.reciprocal(ttnn.add(ttnn.sqrt(norm2), 1e-6)), max=1.0)
        beta1, beta2 = self.group["betas"]
        for i, ((parameter, master, m, v, step), grad) in enumerate(zip(self.states, values, strict=True)):
            master, m, v, _ = ttnn.moreh_adam(
                master, ttnn.mul(grad, scale), m, v, lr=float(self.group["lr"]), beta1=beta1,
                beta2=beta2, eps=self.group["eps"], step=step + 1, compute_kernel_config=self.backend.compute,
            )
            self.states[i] = (parameter, master, m, v, step + 1)
            self.backend.resident_critic[id(parameter)] = cast16(master)
        self.elapsed_ns += perf_counter_ns() - start
        self.calls += 1

    @torch.no_grad()
    def export(self):
        for parameter, master, m, v, step in self.states:
            parameter.copy_(read(untilize(master), parameter.shape))
            self.optimizer.state[parameter] = {
                "step": torch.tensor(float(step)),
                "exp_avg": read(untilize(m), parameter.shape),
                "exp_avg_sq": read(untilize(v), parameter.shape),
            }

    def release(self):
        self.backend.resident_critic.clear()
        self.states.clear()
