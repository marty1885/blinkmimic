"""TTNN BF16 MLPs behind BlinkMimic's PyTorch autograd interface."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
import weakref
from time import perf_counter_ns

import torch
import torch.nn as nn
import ttnn

from . import networks


@dataclass
class Layer:
    kind: str
    weight: int | None = None
    bias: int | None = None
    eps: float = 0.0


def describe(net):
    layers, parameters = [], []
    for module in net:
        if isinstance(module, (nn.Linear, nn.LayerNorm)):
            kind = "linear" if isinstance(module, nn.Linear) else "norm"
            layers.append(Layer(kind, len(parameters), len(parameters) + 1, getattr(module, "eps", 0.0)))
            parameters.extend((module.weight, module.bias))
        elif isinstance(module, nn.SiLU):
            layers.append(Layer("silu"))
        elif isinstance(module, nn.ELU) and module.alpha == 1:
            layers.append(Layer("elu"))
        else:
            raise ValueError(f"Unsupported BlinkMimic MLP layer {module}")
    return layers, parameters


class Blackhole:
    def __init__(self, device):
        self.device = device
        self.cache = {}
        self.forward_calls = 0
        self.backward_calls = 0
        self.forward_ns = 0
        self.backward_ns = 0
        self.fused_norm = None
        if os.environ.get("BLINKMIMIC_FUSED_NORM") == "1":
            from . import _blinkmimic_norm

            self.fused_norm = _blinkmimic_norm
        fidelity = os.environ.get("BLINKMIMIC_MATMUL_FIDELITY", "HiFi4")
        self.compute = ttnn.WormholeComputeKernelConfig(
            math_fidelity=getattr(ttnn.MathFidelity, fidelity),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )

    def upload(self, data, dtype=ttnn.bfloat16):
        return ttnn.from_torch(data.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.device)

    def parameter(self, parameter, vector_dtype):
        key = id(parameter)
        dtype = ttnn.bfloat16 if parameter.ndim == 2 else vector_dtype
        cached = self.cache.get(key)
        if cached is not None and cached[0]() is parameter and cached[1:3] == (parameter._version, dtype):
            return cached[3]
        value = parameter.detach()
        if value.ndim == 1:
            value = value.unsqueeze(0)
        device_value = self.upload(value, dtype)
        self.cache[key] = (weakref.ref(parameter), parameter._version, dtype, device_value)
        return device_value

    def matmul(self, a, b, *, transpose_a=False, transpose_b=False):
        return ttnn.matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b, compute_kernel_config=self.compute)

    def run(self, net, x):
        if x.device.type != "cpu":
            raise ValueError("Blackhole MLPs expect CPU PyTorch tensors")
        layers, parameters = describe(net)
        return _MLP.apply(self, layers, x, *parameters)


def download(tensor):
    return ttnn.to_torch(tensor).float()


def cast32(tensor):
    return ttnn.typecast(tensor, ttnn.float32)


def cast16(tensor):
    return ttnn.typecast(tensor, ttnn.bfloat16)


def parameter_types(layers, fused_norm=False):
    return tuple(
        dtype for layer in layers if layer.weight is not None
        for dtype in (ttnn.float32 if layer.kind == "norm" and not fused_norm else ttnn.bfloat16,) * 2
    )


def forward_tiles(backend, layers, weights, y):
    tape = []
    for layer in layers:
        if layer.kind == "linear":
            w = weights[layer.weight]
            b = weights[layer.bias]
            tape.append((y, w))
            y = ttnn.linear(y, w, bias=b, transpose_b=True, compute_kernel_config=backend.compute)
        elif layer.kind == "norm" and backend.fused_norm:
            h, w = y.shape
            values = ttnn.view(y, (1, 1, h, w))
            gamma = ttnn.view(weights[layer.weight], (1, 1, 1, w))
            bias = ttnn.view(weights[layer.bias], (1, 1, 1, w))
            y, mean, rstd = backend.fused_norm.forward(values, gamma, bias, layer.eps)
            tape.append((values, mean, rstd, gamma))
            y = ttnn.view(y, (h, w))
        elif layer.kind == "norm":
            w = weights[layer.weight]
            b = weights[layer.bias]
            z = cast32(y)
            centered = ttnn.sub(z, ttnn.mean(z, dim=-1, keepdim=True))
            variance = ttnn.mean(ttnn.square(centered), dim=-1, keepdim=True)
            inv_std = ttnn.rsqrt(ttnn.add(variance, layer.eps))
            normalized = ttnn.mul(centered, inv_std)
            tape.append((normalized, inv_std, w))
            y = cast16(ttnn.add(ttnn.mul(normalized, w), b))
        else:
            tape.append((y,))
            y = ttnn.silu(y) if layer.kind == "silu" else ttnn.elu(y)
    return y, tape


def backward_tiles(backend, layers, tape, g, needs, requires_input_grad, convert):
    gradients = [None] * len(needs)
    for index in reversed(range(len(layers))):
        layer = layers[index]
        saved = tape[index]
        if layer.kind == "linear":
            x, w = saved
            if needs[layer.weight]:
                gradients[layer.weight] = convert(backend.matmul(g, x, transpose_a=True), layer.weight)
            if needs[layer.bias]:
                gradients[layer.bias] = convert(cast16(ttnn.sum(cast32(g), dim=0, keepdim=True)), layer.bias)
            if index or requires_input_grad:
                g = backend.matmul(g, w)
        elif layer.kind == "norm" and backend.fused_norm:
            values, mean, rstd, gamma = saved
            h, w = g.shape
            grad_4d = ttnn.view(g, (1, 1, h, w))
            dx, dw, db = backend.fused_norm.backward(
                values, gamma, mean, rstd, grad_4d, needs[layer.weight], needs[layer.bias]
            )
            if dw is not None:
                gradients[layer.weight] = convert(ttnn.view(dw, (1, w)), layer.weight)
            if db is not None:
                gradients[layer.bias] = convert(ttnn.view(db, (1, w)), layer.bias)
            g = ttnn.view(dx, (h, w))
        elif layer.kind == "norm":
            normalized, inv_std, w = saved
            g32 = cast32(g)
            if needs[layer.weight]:
                gradients[layer.weight] = convert(ttnn.sum(ttnn.mul(g32, normalized), dim=0, keepdim=True), layer.weight)
            if needs[layer.bias]:
                gradients[layer.bias] = convert(ttnn.sum(g32, dim=0, keepdim=True), layer.bias)
            scaled = ttnn.mul(g32, w)
            mean = ttnn.mean(scaled, dim=-1, keepdim=True)
            moment = ttnn.mean(ttnn.mul(scaled, normalized), dim=-1, keepdim=True)
            g = cast16(ttnn.mul(ttnn.sub(ttnn.sub(scaled, mean), ttnn.mul(normalized, moment)), inv_std))
        elif layer.kind == "silu":
            g = ttnn.silu_bw(g, saved[0])[0]
        else:
            g = ttnn.elu_bw(g, saved[0], alpha=1.0)[0]
    return g, gradients


class _MLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, layers, x, *parameters):
        start = perf_counter_ns()
        backend.forward_calls += 1
        weights = [backend.parameter(p, dtype) for p, dtype in zip(parameters, parameter_types(layers, backend.fused_norm), strict=True)]
        y = backend.upload(x.reshape(-1, x.shape[-1]))
        y, ctx.tape = forward_tiles(backend, layers, weights, y)
        ctx.backend = backend
        ctx.layers = layers
        ctx.input_shape = x.shape
        ctx.parameter_shapes = [p.shape for p in parameters]
        output = download(y).reshape(*x.shape[:-1], y.shape[-1])
        backend.forward_ns += perf_counter_ns() - start
        return output

    @staticmethod
    def backward(ctx, output_gradient):
        backend = ctx.backend
        start = perf_counter_ns()
        backend.backward_calls += 1
        g = backend.upload(output_gradient.reshape(-1, output_gradient.shape[-1]))
        needs_input = ctx.needs_input_grad[2]

        def convert(tensor, index):
            return download(tensor).reshape(ctx.parameter_shapes[index])

        g, gradients = backward_tiles(
            backend, ctx.layers, ctx.tape, g, ctx.needs_input_grad[3:], needs_input, convert
        )
        input_gradient = download(g).reshape(ctx.input_shape) if needs_input else None
        backend.backward_ns += perf_counter_ns() - start
        return None, None, input_gradient, *gradients


@contextmanager
def mlp_backend(name, device_id=0):
    """Temporarily select a backend without changing model or checkpoint keys."""
    old_run_mlp = networks.run_mlp
    if name == "torch":
        def torch_bf16(net, x):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return net(x).float()

        networks.run_mlp = torch_bf16
        try:
            yield None
        finally:
            networks.run_mlp = old_run_mlp
        return
    if name != "blackhole":
        raise ValueError(f"Unknown MLP backend {name}")
    implementation = os.environ.get("BLINKMIMIC_MLP_EXECUTION", "host-layout")
    if implementation not in ("host-layout", "device-layout", "trace"):
        raise ValueError(f"Unknown Blackhole MLP execution path {implementation}")
    trace_size = 64 << 20 if implementation == "trace" else 0
    device = ttnn.open_device(device_id=device_id, trace_region_size=trace_size)
    backend = None
    try:
        if implementation == "host-layout":
            backend = Blackhole(device)
        else:
            from .blackhole_trace import DeviceLayoutBlackhole

            backend = DeviceLayoutBlackhole(device, trace=implementation == "trace")
        networks.run_mlp = backend.run
        yield backend
    finally:
        networks.run_mlp = old_run_mlp
        if backend is not None:
            if implementation != "host-layout":
                backend.release()
            backend.cache.clear()
        ttnn.close_device(device)
