"""Run BlinkMimic's Muon orthogonalization on device with BF16 inputs and output."""

from time import perf_counter_ns

import torch
import ttnn

from .blackhole import cast16, cast32
from .blackhole_trace import read, row_host, tile, untilize


class BlackholeMuon:
    def __init__(self, backend):
        self.backend = backend
        self.programs = {}
        self.calls = 0
        self.elapsed_ns = 0

    def _newton_schulz(self, x, coefficients, steps):
        a, b, c = coefficients
        config = self.backend.compute
        for _ in range(steps):
            gram = ttnn.matmul(x, x, transpose_b=True, compute_kernel_config=config)
            gram2 = ttnn.matmul(gram, gram, dtype=ttnn.float32, compute_kernel_config=config)
            update = cast16(ttnn.add(ttnn.mul(cast32(gram), b), ttnn.mul(gram2, c)))
            product = ttnn.matmul(update, x, dtype=ttnn.float32, compute_kernel_config=config)
            x = cast16(ttnn.add(ttnn.mul(cast32(x), a), product))
        return untilize(x)

    @torch.no_grad()
    def __call__(self, gradient, coefficients, steps, eps):
        start = perf_counter_ns()
        transposed = gradient.shape[0] > gradient.shape[1]
        x = gradient.bfloat16()
        x = x.T.contiguous() if transposed else x
        x.div_(x.norm().clamp(min=eps))
        if x.shape[0] % 32 or x.shape[1] % 32:
            raise ValueError("Blackhole Muon requires matrices aligned to 32 elements")
        device = self.backend.device
        host = row_host(x)
        if self.backend.trace:
            key = (tuple(x.shape), tuple(coefficients), steps)
            program = self.programs.get(key)
            if program is None:
                input_tensor = ttnn.to_device(host, device)
                warm = self._newton_schulz(tile(input_tensor), coefficients, steps)
                ttnn.synchronize_device(device)
                del warm
                trace = ttnn.begin_trace_capture(device, cq_id=0)
                try:
                    result = self._newton_schulz(tile(input_tensor), coefficients, steps)
                finally:
                    ttnn.end_trace_capture(device, trace, cq_id=0)
                program = input_tensor, trace, result
                self.programs[key] = program
            input_tensor, trace, result = program
            ttnn.copy_host_to_device_tensor(host, input_tensor, cq_id=0)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
        else:
            result = self._newton_schulz(tile(ttnn.to_device(host, device)), coefficients, steps)
        result = read(result, x.shape)
        self.calls += 1
        self.elapsed_ns += perf_counter_ns() - start
        return result.T if transposed else result

    def release(self):
        for _, trace, _ in self.programs.values():
            ttnn.release_trace(self.backend.device, trace)
        self.programs.clear()
