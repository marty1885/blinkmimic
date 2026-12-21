"""Run the critic's independent MSE and backward pass as one TTNN graph."""

from time import perf_counter_ns

import torch
import ttnn

from .blackhole import backward_tiles, cast16, cast32, describe, forward_tiles, parameter_types
from .blackhole_trace import read, row_host, tile, untilize


class BlackholeCriticMSE:
    def __init__(self, backend):
        self.backend = backend
        self.programs = {}
        self.calls = 0
        self.elapsed_ns = 0
        self.cached_rows = 0
        self.adam = None

    def prepare_optimizer(self, optimizer):
        from .blackhole_adam import BlackholeCriticAdam

        self.adam = BlackholeCriticAdam(self.backend, optimizer)

    def _execute(self, layers, weights, input_tile, target_row, batch):
        y, tape = forward_tiles(self.backend, layers, weights, input_tile)
        error = ttnn.sub(cast32(y), tile(target_row))
        # Padded predictions and targets are both zero. Sum across the tile,
        # dividing by the logical number of examples (one prediction for each).
        loss = ttnn.mul(ttnn.sum(ttnn.square(error), dim=[0, 1], keepdim=True), 1.0 / batch)
        upstream = cast16(ttnn.mul(error, 2.0 / batch))
        convert = untilize if self.adam is None else lambda value, _: value
        _, parameter_grads = backward_tiles(
            self.backend, layers, tape, upstream, (True,) * len(weights), False, convert
        )
        return loss, parameter_grads

    @torch.no_grad()
    def prepare(self, model, features):
        # The normalizer is fixed for all critic epochs in a policy update.
        self.cached_rows += features.shape[0]
        return ttnn.to_device(row_host(model.norm(features)), self.backend.device)

    @torch.no_grad()
    def __call__(self, model, x, target, cache=None):
        start = perf_counter_ns()
        backend = self.backend
        layers, params = describe(model.net)
        weights = [backend.parameter(p, dtype) for p, dtype in zip(params, parameter_types(layers, backend.fused_norm), strict=True)]
        inputs = row_host(model.norm(x)) if cache is None else None
        labels = row_host(target.reshape(-1, 1), ttnn.float32)
        device = backend.device
        if backend.trace:
            key = (tuple(id(p) for p in params), tuple(x.shape))
            record = self.programs.get(key)
            if record is None:
                input_row, target_row = ttnn.to_device(inputs, device), ttnn.to_device(labels, device)
                warm = self._execute(layers, weights, tile(input_row), target_row, x.shape[0])
                ttnn.synchronize_device(device)
                del warm
                trace = ttnn.begin_trace_capture(device, cq_id=0)
                try:
                    result = self._execute(layers, weights, tile(input_row), target_row, x.shape[0])
                finally:
                    ttnn.end_trace_capture(device, trace, cq_id=0)
                record = input_row, target_row, trace, result
                self.programs[key] = record
            input_row, target_row, trace, (loss, grads) = record
            ttnn.copy_host_to_device_tensor(inputs, input_row, cq_id=0)
            ttnn.copy_host_to_device_tensor(labels, target_row, cq_id=0)
            ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
        else:
            if cache is None:
                input_tile = tile(ttnn.to_device(inputs, device))
            else:
                indices = ttnn.from_torch(
                    x.unsqueeze(0).to(torch.int32), dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT, device=device
                )
                gathered = ttnn.embedding(indices, cache, layout=ttnn.TILE_LAYOUT)
                input_tile = ttnn.view(gathered, (x.numel(), cache.shape[-1]))
            loss, grads = self._execute(layers, weights, input_tile, ttnn.to_device(labels, device), x.shape[0])
        if self.adam is None:
            for parameter, gradient in zip(params, grads, strict=True):
                parameter.grad = read(gradient, parameter.shape)
        else:
            self.adam.step(grads)
        self.calls += 1
        self.elapsed_ns += perf_counter_ns() - start
        return ttnn.to_torch(loss).reshape(()).float()

    def release(self):
        if self.adam is not None:
            self.adam.release()
        for _, _, trace, _ in self.programs.values():
            ttnn.release_trace(self.backend.device, trace)
        self.programs.clear()
