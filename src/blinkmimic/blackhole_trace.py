"""Device layout conversion and optional static-shape TTNN MLP traces."""

from contextlib import contextmanager
from math import prod
from time import perf_counter_ns
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import ttnn

from .blackhole import Blackhole, backward_tiles, describe, forward_tiles, parameter_types


def row_host(data, dtype=ttnn.bfloat16):
    """Pad the last dimension with zeros so the device can tile complete rows."""
    pad = (-data.shape[-1]) % 32
    if dtype == ttnn.bfloat16:
        data = data.bfloat16()
    data = F.pad(data, (0, pad)) if pad else data.contiguous()
    return ttnn.from_torch(data, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)


def tile(tensor):
    return ttnn.to_layout(tensor, ttnn.TILE_LAYOUT)


def untilize(tensor, _index=None):
    return ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT)


def read(tensor, shape):
    data = ttnn.to_torch(tensor)
    if len(shape) == 1:
        return data[0, :shape[0]].float()
    return data[:prod(shape[:-1]), :shape[-1]].float().reshape(shape)


class DeviceLayoutBlackhole(Blackhole):
    def __init__(self, device, trace=False):
        super().__init__(device)
        self.trace = trace
        self.cases = {}
        self.trace_replays = 0
        self.trace_captures = 0
        self.grad_buffers = None
        self.accum_storage = {}
        self.resident_critic = {}
        self.accum_backups = {}
        self.grad_contributions = 0
        self.grad_downloads = 0
        self.grad_flush_ns = 0

    def upload(self, data, dtype=ttnn.bfloat16):
        return tile(ttnn.to_device(row_host(data, dtype), self.device))

    def parameter(self, param, dtype):
        resident = self.resident_critic.get(id(param))
        if resident is not None:
            return resident
        cached = self.cache.get(id(param))
        same = cached is not None and cached[0]() is param and cached[2] == dtype
        if same and cached[1] == param._version:
            return cached[3]
        value = param.detach()
        if value.ndim == 1:
            value = value.unsqueeze(0)
        elif value.shape[0] % 32:
            value = F.pad(value, (0, 0, 0, (-value.shape[0]) % 32))
        updated = self.upload(value, dtype)
        if self.trace and not same:
            self.accum_storage[id(param)] = ttnn.empty(
                updated.shape, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
            )
            self.accum_backups[id(param)] = ttnn.empty(
                updated.shape, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device
            )
        if self.trace and same:
            ttnn.copy(updated, cached[3])
            updated = cached[3]
        self.cache[id(param)] = (weakref.ref(param), param._version, dtype, updated)
        return updated

    def prepare_parameters(self, networks):
        if not self.trace:
            return
        # Reserve weight and gradient storage before any captured scratch can be reused.
        for network in networks:
            layers, parameters = describe(network)
            for parameter, dtype in zip(parameters, parameter_types(layers, self.fused_norm), strict=True):
                self.parameter(parameter, dtype)

    def run(self, net, x):
        start = perf_counter_ns()
        if x.device.type != "cpu":
            raise ValueError("The Blackhole backend expects CPU PyTorch tensors")
        if any(isinstance(m, nn.LayerNorm) and m.normalized_shape[0] % 32 for m in net):
            raise ValueError("Device tiling requires tile-aligned LayerNorm widths")
        layers, params = describe(net)
        weights = [self.parameter(p, dtype) for p, dtype in zip(params, parameter_types(layers, self.fused_norm), strict=True)]
        self.forward_ns += perf_counter_ns() - start
        out_width = params[-1].numel()
        if not self.trace:
            return _DeviceMLP.apply(self, layers, weights, out_width, x, *params)
        height = x.numel() // x.shape[-1]
        key = (tuple(id(p) for p in params), height, x.shape[-1])
        case = self.cases.get(key)
        if case is None or any(ref() is not p for ref, p in zip(case.parameter_refs, params, strict=True)):
            if case is not None:
                case.release()
            case = ReplayMLP(self, layers, params, weights, height, x.shape[-1], out_width)
            self.cases[key] = case
        if not torch.is_grad_enabled():
            return case.forward(x)
        return _TracedMLP.apply(case, x, *params)

    @contextmanager
    def gradient_batch(self):
        """Accumulate repeated parameter contributions in FP32 before one host read."""
        if self.grad_buffers is not None:
            raise RuntimeError("Blackhole gradient batches cannot be nested")
        self.grad_buffers = {}
        try:
            yield
            start = perf_counter_ns()
            for parameter, tensor in self.grad_buffers.values():
                grad = read(untilize(tensor), parameter.shape)
                if parameter.grad is None:
                    parameter.grad = grad
                else:
                    parameter.grad.add_(grad)
                self.grad_downloads += 1
            self.grad_flush_ns += perf_counter_ns() - start
        finally:
            self.grad_buffers = None

    def claim_captured_gradient(self, parameter):
        key = id(parameter)
        acc = self.accum_storage[key]
        if key not in self.grad_buffers:
            self.grad_buffers[key] = (parameter, acc)
            ttnn.fill(acc, 0.0, output_tensor=acc)
        return acc, self.accum_backups[key]

    def defer(self, parameter, value):
        self.grad_contributions += 1
        buf = self.grad_buffers.get(id(parameter))
        if buf is None:
            # A traced BF16 or FP32 output is overwritten on its next replay.
            # The accumulator must own independent storage.
            temp = ttnn.typecast(value, ttnn.float32) if value.dtype != ttnn.float32 else value
            if self.trace:
                accum = self.accum_storage[id(parameter)]
                ttnn.copy(temp, accum)
            else:
                accum = temp if temp is not value else ttnn.clone(value)
            self.grad_buffers[id(parameter)] = (parameter, accum)
        else:
            temp = ttnn.typecast(value, ttnn.float32) if value.dtype != ttnn.float32 else value
            ttnn.add(buf[1], temp, output_tensor=buf[1])

    def release(self):
        ttnn.synchronize_device(self.device)
        for case in self.cases.values():
            case.release()
        self.cases.clear()


class _DeviceMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, layers, weights, out_width, x, *params):
        start = perf_counter_ns()
        backend.forward_calls += 1
        y = backend.upload(x.reshape(-1, x.shape[-1]))
        y, ctx.tape = forward_tiles(backend, layers, weights, y)
        ctx.backend = backend
        ctx.layers = layers
        ctx.input_shape = x.shape
        ctx.params = params
        output = read(untilize(y), (*x.shape[:-1], out_width))
        backend.forward_ns += perf_counter_ns() - start
        return output

    @staticmethod
    def backward(ctx, gradient):
        start = perf_counter_ns()
        backend = ctx.backend
        backend.backward_calls += 1
        input_grad = ctx.needs_input_grad[4]
        g = backend.upload(gradient.reshape(-1, gradient.shape[-1]))

        def convert(tensor, index):
            parameter = ctx.params[index]
            if backend.grad_buffers is not None:
                backend.defer(parameter, tensor)
                return None
            return read(untilize(tensor), parameter.shape)

        g, grads = backward_tiles(backend, ctx.layers, ctx.tape, g, ctx.needs_input_grad[5:], input_grad, convert)
        dx = read(untilize(g), ctx.input_shape) if input_grad else None
        backend.backward_ns += perf_counter_ns() - start
        return None, None, None, None, dx, *grads


class ReplayMLP:
    def __init__(self, backend, layers, params, weights, height, in_width, out_width):
        self.backend = backend
        self.layers = layers
        self.parameter_refs = [weakref.ref(p) for p in params]
        self.parameter_shapes = [p.shape for p in params]
        self.weights = weights
        self.height = height
        self.out_width = out_width
        device = backend.device
        self.x = ttnn.to_device(row_host(torch.zeros(height, in_width, dtype=torch.bfloat16)), device)
        self.g = None
        self.forward_trace = None
        self.backward_traces = {}

    def _capture(self, execute):
        warmed = execute()
        ttnn.synchronize_device(self.backend.device)
        del warmed
        trace = ttnn.begin_trace_capture(self.backend.device, cq_id=0)
        try:
            output = execute()
        finally:
            ttnn.end_trace_capture(self.backend.device, trace, cq_id=0)
        self.backend.trace_captures += 1
        return trace, output

    def _replay(self, trace):
        ttnn.execute_trace(self.backend.device, trace, cq_id=0, blocking=False)
        self.backend.trace_replays += 1

    def _write(self, x, target):
        host = row_host(x.reshape(self.height, x.shape[-1]))
        ttnn.copy_host_to_device_tensor(host, target, cq_id=0)

    def forward(self, x):
        start = perf_counter_ns()
        self.backend.forward_calls += 1
        self._write(x, self.x)
        if self.forward_trace is None:
            def execute():
                y, _ = forward_tiles(self.backend, self.layers, self.weights, tile(self.x))
                return untilize(y)

            self.forward_trace = self._capture(execute)
        trace, y = self.forward_trace
        self._replay(trace)
        result = read(y, (*x.shape[:-1], self.out_width))
        self.backend.forward_ns += perf_counter_ns() - start
        return result

    def backward(self, x, grad, needs_input, needs_params):
        start = perf_counter_ns()
        self.backend.backward_calls += 1
        if self.g is None:
            host = row_host(torch.zeros(self.height, self.out_width, dtype=torch.bfloat16))
            self.g = ttnn.to_device(host, self.backend.device)
        self._write(x, self.x)
        self._write(grad, self.g)
        defer = self.backend.grad_buffers is not None
        accumulators = {
            i: self.backend.claim_captured_gradient(ref())
            for i, (req, ref) in enumerate(zip(needs_params, self.parameter_refs, strict=True))
            if defer and req
        }
        key = (needs_input, needs_params, defer)
        record = self.backward_traces.get(key)
        if record is None:
            def convert(tensor, index):
                if not defer:
                    return untilize(tensor)
                buffer, _ = accumulators[index]
                update = cast32(tensor) if tensor.dtype != ttnn.float32 else tensor
                ttnn.add(buffer, update, output_tensor=buffer)
                return None

            def execute():
                _, tape = forward_tiles(self.backend, self.layers, self.weights, tile(self.x))
                dx, params = backward_tiles(
                    self.backend, self.layers, tape, tile(self.g), needs_params, needs_input, convert
                )
                return untilize(dx) if needs_input else None, params

            # Warmup and capture can both execute. Back up the contributions
            # from earlier calls and restore them before the real replay.
            for buffer, backup in accumulators.values():
                ttnn.copy(buffer, backup)
            record = self._capture(execute)
            for buffer, backup in accumulators.values():
                ttnn.copy(backup, buffer)
            self.backward_traces[key] = record
        trace, (dx, params) = record
        self._replay(trace)
        if defer:
            self.backend.grad_contributions += len(accumulators)
        param_grads = [read(value, shape) if value is not None else None
                       for value, shape in zip(params, self.parameter_shapes, strict=True)]
        grad_x = read(dx, x.shape) if dx is not None else None
        self.backend.backward_ns += perf_counter_ns() - start
        return grad_x, param_grads

    def release(self):
        for trace, _ in self.backward_traces.values():
            ttnn.release_trace(self.backend.device, trace)
        self.backward_traces.clear()
        if self.forward_trace is not None:
            ttnn.release_trace(self.backend.device, self.forward_trace[0])
            self.forward_trace = None


class _TracedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, case, x, *params):
        ctx.case = case
        ctx.save_for_backward(x, *params)
        return case.forward(x)

    @staticmethod
    def backward(ctx, gradient):
        # Reading saved_tensors checks that the PyTorch optimizer hasn't changed any
        # of the parameters since forward. The trace recomputes its BF16 activations.
        x = ctx.saved_tensors[0]
        dx, grads = ctx.case.backward(x, gradient, ctx.needs_input_grad[1], ctx.needs_input_grad[2:])
        return None, dx, *grads
