"""TTML networks and differentiable frame-local dynamics."""

from contextlib import contextmanager
import os

import numpy as np
import ttml
import ttnn

from . import resident_heading
from . import resident_history, resident_linear_placement
from . import resident_delta
from . import resident_affine
from . import resident_norm_silu
from . import resident_ops as d
from . import resident_product as products
from .resident_rotation import placed_rotation, rodrigues
from .resident_motion_step import joint_step, motion_step


def upload(values, dtype=ttnn.float32, trainable=False):
    array = np.asarray(values, dtype=np.float32)
    array = array.reshape(1, 1, -1, array.shape[-1])
    tensor = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(array), new_type=dtype)
    tensor.set_requires_grad(trainable)
    return tensor


@contextmanager
def no_grad():
    ctx = d.context()
    mode = ctx.get_gradient_mode()
    ctx.set_gradient_mode(ttml.autograd.GradMode.DISABLED)
    try:
        yield
    finally:
        ctx.set_gradient_mode(mode)


@contextmanager
def frozen(*nets):
    params = [p for net in nets for p in net.parameters.values()]
    for param in params:
        param.set_requires_grad(False)
    try:
        yield
    finally:
        for param in params:
            param.set_requires_grad(True)


class Normalizer:
    def __init__(self, state, key, eps=1e-2):
        self.mean = upload(state[key + ".mean"])
        self.var = upload(state[key + ".var"])
        self.count = upload([int(state[key + ".count"])])
        self.eps = eps

    def update(self, x):
        n = x.shape()[2]
        v = d.raw(x)
        count, avg, variance = d.raw(self.count), d.raw(self.mean), d.raw(self.var)
        stats = None
        if os.environ.get("BLINKMIMIC_FUSED_NORMALIZER_STATS", "1") == "1":
            stats = resident_affine.column_stats(v)
        if stats is None:
            mean = ttnn.mean(v, dim=[2], keepdim=True)
            centered = ttnn.subtract(v, mean)
            var = ttnn.mean(ttnn.square(centered), dim=[2], keepdim=True)
        else:
            mean, var = stats
        active = ttnn.lt(count, 200_000_000.0)
        new_count = ttnn.add(count, float(n))
        weight = ttnn.where(active, ttnn.multiply(ttnn.reciprocal(new_count), float(n)), 0.0)
        keep = ttnn.rsub(weight, 1.0)
        delta = ttnn.subtract(mean, avg)
        updated_var = ttnn.add(
            ttnn.add(ttnn.multiply(variance, keep), ttnn.multiply(var, weight)),
            ttnn.multiply(ttnn.square(delta), ttnn.multiply(weight, keep)),
        )
        ttnn.add(avg, ttnn.multiply(delta, weight), output_tensor=avg)
        ttnn.copy(updated_var, variance)
        ttnn.copy(ttnn.where(active, new_count, count), count)

    def std(self):
        return d.leaf(ttnn.sqrt(ttnn.add(d.raw(self.var), self.eps**2)))

    def affine(self):
        return self.mean, d.reciprocal(self.std())

    def normalize(self, x, affine=None, *, output_dtype=ttnn.float32):
        if affine is not None and len(affine) == 3:
            _, scale, offset = affine
            value = d.mac(x, scale, offset)
        else:
            mean, scale = self.affine() if affine is None else affine
            if os.environ.get("BLINKMIMIC_FUSED_FEATURE_AFFINE", "1") == "1":
                fused = resident_affine.normalize(x, mean, scale, output_dtype)
                if fused is not None:
                    return fused
            value = d.mul(d.sub(x, mean), scale)
        return d.cast(value, output_dtype)

    def restore(self, x, std=None):
        return d.add(d.mul(x, self.std() if std is None else std), self.mean)


class MLP:
    def __init__(self, state, prefix, activation, layernorm=False):
        self.blocks = []
        self.parameters = ttml.NamedParameters()
        weights = sorted(
            (key for key in state if key.startswith(prefix + ".") and key.endswith(".weight")),
            key=lambda key: int(key.split(".")[-2]),
        )
        for name in weights:
            key = name.removesuffix(".weight")
            weight = upload(state[name], trainable=True)
            bias = upload(state[key + ".bias"], trainable=True)
            self.parameters[name] = weight
            self.parameters[key + ".bias"] = bias
            self.blocks.append((weight, bias, state[name].ndim == 1))
        linear_weights = [name for name in weights if state[name].ndim == 2]
        self.hidden_weights = tuple(linear_weights[1:-1])
        self.activation = activation
        if not self.blocks or self.blocks[-1][2] or layernorm != any(block[2] for block in self.blocks):
            raise ValueError(f"Unexpected MLP weights for {prefix}")
        self.recurrent_norm_scale = None
        if (layernorm and self.activation is ttml.ops.unary.silu
                and os.environ.get("BLINKMIMIC_RECURRENT_NORM_SILU", "0") == "1"
                and d.context().get_device().arch() == ttnn.Arch.BLACKHOLE):
            self.recurrent_norm_scale = resident_norm_silu.constants(d.context().get_device())

    def prepare(self, *, actor=False, history_layout=False, recurrent_rows=None):
        cache_norm = os.environ.get("BLINKMIMIC_FUSE_RECURRENT_GEOMETRY") == "1"
        norm_scale = self.recurrent_norm_scale if actor else None
        low_precision = os.environ.get("BLINKMIMIC_RECURRENT_NORM_BFP8", "off") if norm_scale is not None else "off"
        norm_bfp8 = recurrent_rows == 1280 and low_precision in ("forward", "both")
        activation_dtype = ttnn.bfloat8_b if norm_bfp8 else ttnn.bfloat16
        adjoint_dtype = ttnn.bfloat8_b if norm_bfp8 and low_precision == "both" else ttnn.bfloat16
        norm_scratch = None
        if (norm_scale is not None and recurrent_rows in (1024, 1280)
                and os.environ.get("BLINKMIMIC_RECURRENT_NORM_L1", "0") == "1"):
            # The frozen projection's input adjoint only reads its weights
            # and incoming gradient. It does not need the saved activation.
            # All uses of this buffer are ordered on the rollout's command queue.
            norm_scratch = ttnn.empty((1, 1, recurrent_rows, 1024), dtype=activation_dtype,
                                      layout=ttnn.TILE_LAYOUT, device=d.context().get_device(),
                                      memory_config=ttnn.L1_MEMORY_CONFIG)
        norm_input_grad = None
        if norm_bfp8 and low_precision == "both" and os.environ.get("BLINKMIMIC_RECURRENT_L1_VJP", "0") == "1":
            # Only the immediately preceding normalization reads this derivative.
            # The backward program consumes it before reusing the scratch.
            norm_input_grad = ttnn.empty(
                (1, 1, recurrent_rows, 1024), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=d.context().get_device(), memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        silu_grad_l1 = None
        if (not actor and recurrent_rows == 2048 and self.activation is ttml.ops.unary.silu
                and os.environ.get("BLINKMIMIC_WORLD_SILU_ADJOINT_L1", "1") == "1"
                and d.raw(self.blocks[0][0]).device().arch() == ttnn.Arch.BLACKHOLE):
            # Each linear, SiLU, and LayerNorm adjoint consumes its input before
            # the preceding hidden layer or timestep reuses these buffers.
            device = d.raw(self.blocks[0][0]).device()
            shape = (1, 1, recurrent_rows, 1024)
            norm_input_grad, silu_grad_l1 = (
                ttnn.empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
                for _ in range(2)
            )
        prepared = []
        for i, (w, b, norm) in enumerate(self.blocks):
            if norm:
                cached = ((d.cast(w, ttnn.bfloat16), d.cast(b, ttnn.bfloat16))
                          if cache_norm and not w.get_requires_grad() else None)
                if cached is not None and norm_scale is not None and w.shape()[3] == 1024:
                    cached = (*cached, norm_scale, norm_scratch, activation_dtype, adjoint_dtype)
                prepared.append(cached)
            else:
                prepared.append(SequenceLinear(
                    w, b, elu=self.activation is d.elu and i + 1 < len(self.blocks), actor=actor,
                    history_layout=history_layout and i == 0,
                    norm_bfp8=norm_bfp8 and i > 0 and self.blocks[i - 1][2],
                    input_grad_l1=(norm_input_grad if i > 0 and self.blocks[i - 1][2]
                                   and (silu_grad_l1 is None or w.shape()[3] == 1024) else None),
                    silu_grad_l1=(silu_grad_l1 if i > 0 and self.blocks[i - 1][2]
                                  and w.shape()[3] == 1024 else None),
                    decoder_bfp8=(actor and recurrent_rows == 1280 and self.activation is d.elu
                                  and os.environ.get("BLINKMIMIC_RECURRENT_DECODER_BFP8", "0") == "1"),
                ))
        if (self.activation is d.elu and actor and recurrent_rows == 1280
                and os.environ.get("BLINKMIMIC_PLACED_DECODER_TAIL", "0") == "1"
                and os.environ.get("BLINKMIMIC_FUSED_DECODER_VJP_CHAIN", "1") == "1"
                and tuple(prepared[-2].w.shape)[2:] == (256, 512)
                and tuple(prepared[-1].w.shape)[2:] == (29, 256)
                and prepared[-2].w.dtype == prepared[-1].w.dtype == ttnn.bfloat16
                and prepared[-1].w.device().arch() == ttnn.Arch.BLACKHOLE):
            from . import placed_decoder

            producer, consumer = prepared[-2:]
            w1, w2 = (ttnn.transpose(layer.w, -2, -1) for layer in (producer, consumer))
            cached = placed_decoder.prepare_weights(w1, w2, consumers=2)
            cached[2]()
            producer.placed_tail = (w1, w2, cached)
        return tuple(prepared)

    def __call__(self, x, prepared=None, *, step=None, native_output=False, history_projection=None):
        if (step is not None and self.activation is d.elu and prepared and len(prepared) > 1
                and isinstance(prepared[1], SequenceLinear) and prepared[1].decoder_input_grad is not None):
            return decoder_chain(x, prepared, step, history_projection=history_projection)
        for i, (w, b, norm) in enumerate(self.blocks):
            layer = prepared[i] if prepared is not None else None
            dense_input_slot = layer.input_slot(step) if i == 0 and isinstance(layer, SequenceLinear) else None
            if not (isinstance(layer, SequenceLinear) and layer.accepts_bfp8 and d.raw(x).dtype == ttnn.bfloat8_b):
                x = d.cast(x, ttnn.bfloat16, destination=dense_input_slot)
            if layer is not None:
                if norm:
                    if len(layer) == 6:
                        fused = resident_norm_silu.apply(x, *layer)
                        if fused is not None:
                            x = fused
                            continue
                    x = ttml.ops.layernorm.layernorm(x, *layer[:2], epsilon=1e-5)
                else:
                    next_layer = prepared[i + 1] if step is not None and i + 1 < len(prepared) else None
                    target = next_layer.input_slot(step) if isinstance(next_layer, SequenceLinear) else None
                    x = layer(x, step=step, destination=target)
            else:
                w, b = d.cast(w, ttnn.bfloat16), d.cast(b, ttnn.bfloat16)
                if norm:
                    previous = prepared[i - 1] if step is not None and prepared is not None else None
                    slot = previous.gradient_slot(step) if isinstance(previous, SequenceLinear) else None
                    if (slot is not None and self.activation is ttml.ops.unary.silu
                            and os.environ.get("BLINKMIMIC_FUSED_WORLD_NORM_BACKWARD", "0") == "1"):
                        from . import resident_silu_layernorm_bw

                        following = prepared[i + 1]
                        activation_slot = following.input_slot(step) if isinstance(following, SequenceLinear) else None
                        if activation_slot is not None:
                            fused = resident_silu_layernorm_bw.apply(x, w, b, slot, activation_slot)
                            if fused is not None:
                                x = fused
                                continue
                    placed_norm = layernorm_into(x, w, b, slot) if slot is not None else None
                    x = ttml.ops.layernorm.layernorm(x, w, b, epsilon=1e-5) if placed_norm is None else placed_norm
                else:
                    if (self.activation is d.elu and i < len(self.blocks) - 1 and not self.blocks[i + 1][2]
                            and os.environ.get("BLINKMIMIC_FUSED_LINEAR_ELU", "0") == "1"):
                        activated = resident_linear_placement.elu_projection(x, w, b)
                        if activated is not None:
                            x = activated
                            continue
                    placed = resident_linear_placement.configured(x, w, b)
                    x = ttml.ops.linear.linear(x, w, b) if placed is None else placed
            activation_fused = not norm and layer is not None and layer.elu
            if not activation_fused and i < len(self.blocks) - 1 and (norm or not self.blocks[i + 1][2]):
                next_layer = prepared[i + 1] if step is not None and prepared is not None else None
                slot = next_layer.input_slot(step) if isinstance(next_layer, SequenceLinear) else None
                if norm and slot is not None and self.activation is ttml.ops.unary.silu:
                    grad_buffer = next_layer.silu_grad_l1
                    memory = grad_buffer.memory_config() if grad_buffer is not None else d.raw(x).memory_config()
                    def silu_backward(g, _output, inputs, _active, target=grad_buffer, config=memory):
                        from . import resident_silu_adjoint

                        grad = resident_silu_adjoint.execute(g, inputs[0], target)
                        if grad is not None:
                            return (grad,)
                        return tuple(ttnn.silu_bw(g, inputs[0], memory_config=config, input_grad=target))

                    x = d.op(lambda value: ttnn.silu(value, output_tensor=slot), silu_backward, x)
                else:
                    x = self.activation(x)
        if native_output:
            return x
        final_layer = prepared[-1] if prepared is not None else None
        gradient_destination = final_layer.gradient_slot(step) if isinstance(final_layer, SequenceLinear) else None
        return d.cast(x, ttnn.float32, gradient_destination=gradient_destination)


def layernorm_into(x, weight, bias, gradient_slot):
    try:
        from ._blinkmimic_norm import backward_into, forward
    except ImportError:
        return None
    if not x.get_requires_grad() or gradient_slot.dtype != d.raw(x).dtype:
        return None
    if d.context().get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return None
    value, mean, rstd = forward(d.raw(x), d.raw(weight), d.raw(bias), 1e-5)

    def backward(gradient, _output, inputs, active):
        return backward_into(inputs[0], inputs[1], mean, rstd, gradient, gradient_slot, active[1], active[2])

    return d.op(lambda *_: value, backward, x, weight, bias)

class SequenceLinear:
    """Compute input gradients in recurrence order and batch parameter gradients."""

    def __init__(self, weight, bias, elu=False, *, actor=False, history_layout=False,
                 norm_bfp8=False, decoder_bfp8=False, input_grad_l1=None, silu_grad_l1=None):
        self.weight, self.bias = weight, bias
        self.elu = elu
        self.actor = actor
        self.history_layout = history_layout
        self.input_folded = False
        self.output_folded = False
        original = d.raw(weight)
        dimensions = original.shape[3], original.shape[2]
        decoder_bfp8 = decoder_bfp8 and original.device().arch() == ttnn.Arch.BLACKHOLE
        self.pack_activation = decoder_bfp8 and dimensions == (1022, 2048)
        self.accepts_bfp8 = norm_bfp8 or (decoder_bfp8 and dimensions == (2048, 1024))
        # With both parameters set to one, the supported SELU epilogue is ELU.
        self.activation = (
            ttnn.UnaryWithParam(ttnn.UnaryOpType.SELU, 1.0, 1.0)
            if actor and elu and original.device().arch() == ttnn.Arch.BLACKHOLE
            and dimensions in ((1022, 2048), (2048, 1024))
            and (decoder_bfp8 or os.environ.get("BLINKMIMIC_RECURRENT_ELU_EPILOGUE", "0") == "1")
            else None
        )
        self.trainable = weight.get_requires_grad()
        self.input_grad_l1 = input_grad_l1
        self.silu_grad_l1 = silu_grad_l1 if not self.trainable and dimensions[0] == 1024 else None
        mode = os.environ.get("BLINKMIMIC_ACTOR_BFP8", "off") if actor else "off"
        self.bfp8 = self.pack_activation or self.accepts_bfp8 or (
            (mode == "all" or (mode == "frozen" and not self.trainable))
            and all(dim % 32 == 0 for dim in list(original.shape)[-2:])
        )
        weight_memory = ttnn.L1_MEMORY_CONFIG if self.input_grad_l1 is not None else None
        self.w = ttnn.typecast(original, ttnn.bfloat8_b if self.bfp8 else ttnn.bfloat16, memory_config=weight_memory)
        if history_layout:
            if self.w.dtype == ttnn.bfloat8_b:
                tiled = resident_history.remap_weight(ttnn.typecast(original, ttnn.bfloat16), to_aligned=True)
                self.w = ttnn.typecast(tiled, ttnn.bfloat8_b)
            else:
                self.w = resident_history.remap_weight(self.w, to_aligned=True)
        self.b = ttnn.typecast(d.raw(bias), ttnn.bfloat16)
        grid = self.w.device().compute_with_storage_grid_size()
        grid_x, grid_y = grid.x, grid.y
        if actor and (grid_setting := os.environ.get("BLINKMIMIC_ACTOR_GRID")):
            grid_x, grid_y = map(int, grid_setting.split("x"))
            if not (1 <= grid_x <= grid.x and 1 <= grid_y <= grid.y):
                raise ValueError(f"Invalid actor grid {grid_setting} for {grid.x}x{grid.y}")
        self.grid = ttnn.CoreGrid(x=grid_x, y=grid_y)
        self.l1_scratch_bytes = int(os.environ.get("BLINKMIMIC_LINEAR_L1_MB", "2")) * 1024 * 1024
        fidelity = getattr(ttnn.MathFidelity, os.environ.get("BLINKMIMIC_LINEAR_FIDELITY", "HiFi4"))
        self.elu_gradient_ops = None
        if elu and os.environ.get("BLINKMIMIC_FUSE_ELU_GRAD", "0") == "1":
            unary = ttnn.UnaryOpType
            self.elu_gradient_ops = [
                ttnn.UnaryWithParam(unary.NEG), ttnn.UnaryWithParam(unary.RELU),
                ttnn.UnaryWithParam(unary.NEG), ttnn.UnaryWithParam(unary.ADD_UNARY_SFPU, 1.0),
            ]
        self.config = ttnn.init_device_compute_kernel_config(
            self.w.device().arch(), math_fidelity=fidelity, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.tape = []
        self.input_root = None
        self.gradient_root = None
        self.sequence_batch = 0
        self.decoder_input_grad = None
        self.placed_tail = None
        self.compute_config = self.config
        if self.bfp8:
            bfp8_fidelity = getattr(ttnn.MathFidelity, os.environ.get("BLINKMIMIC_ACTOR_BFP8_FIDELITY", "HiFi2"))
            self.compute_config = ttnn.init_device_compute_kernel_config(
                self.w.device().arch(), math_fidelity=bfp8_fidelity, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True,
            )

    def fold_input_affine(self, scale, offset):
        # (x * scale + offset) @ W.T + b
        # equals x @ (W * scale).T + (offset @ W.T + b).
        correction = ttnn.matmul(
            ttnn.typecast(d.raw(offset), ttnn.bfloat16), self.w, transpose_b=True,
            dtype=ttnn.float32, core_grid=self.grid, compute_kernel_config=self.config,
        )
        weights = ttnn.multiply(ttnn.typecast(self.w, ttnn.float32), d.raw(scale))
        bias = ttnn.add(ttnn.typecast(self.b, ttnn.float32), correction)
        self.w = ttnn.typecast(weights, ttnn.bfloat16)
        self.b = ttnn.typecast(bias, ttnn.bfloat16)
        self.input_folded = True

    def fold_output_affine(self, scale, offset):
        # Output channels are rows of the projection weight.
        gain = ttnn.transpose(d.raw(scale), -2, -1)
        weights = ttnn.multiply(ttnn.typecast(self.w, ttnn.float32), gain)
        bias = ttnn.mac(ttnn.typecast(self.b, ttnn.float32), d.raw(scale), d.raw(offset))
        self.w = ttnn.typecast(weights, ttnn.bfloat16)
        self.b = ttnn.typecast(bias, ttnn.bfloat16)
        self.output_folded = True

    def allocate_sequence(self, batch, steps, *, decoder_scratch=False):
        self.sequence_batch = batch
        device = self.w.device()
        banks = d.dram_banks(device)

        def tape(width, dtype):
            if ((batch // 32) * ((width + 31) // 32)) % banks:
                return None
            return ttnn.empty((1, 1, batch * steps, width), dtype=dtype,
                              layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        self.input_root = tape(self.w.shape[3], ttnn.bfloat8_b if self.accepts_bfp8 else ttnn.bfloat16)
        self.gradient_root = tape(self.w.shape[2], ttnn.bfloat16)
        if (decoder_scratch and self.actor and self.elu_gradient_ops is None and batch == 1280 and device.arch() == ttnn.Arch.BLACKHOLE
                and os.environ.get("BLINKMIMIC_FUSED_DECODER_VJP_CHAIN", "1") == "1"
                and os.environ.get("BLINKMIMIC_FUSED_SEQUENCE_ELU_ADJOINT", "1") == "1"):
            self.decoder_input_grad = ttnn.empty(
                (1, 1, batch, self.w.shape[3]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )

    def input_slot(self, step):
        if self.input_root is None or step is None:
            return None
        return ttnn.narrow(self.input_root, 2, step * self.sequence_batch, self.sequence_batch)

    def gradient_slot(self, step):
        if self.gradient_root is None or step is None:
            return None
        return ttnn.narrow(self.gradient_root, 2, step * self.sequence_batch, self.sequence_batch)

    def project(self, value, destination):
        activation = self.activation if value.shape[2] == 1280 else None
        standalone_elu = self.elu and activation is None
        use_l1 = standalone_elu and value.shape[2] * self.w.shape[2] * 2 <= self.l1_scratch_bytes
        scratch = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
        dtype = ttnn.bfloat8_b if self.pack_activation and activation is not None else ttnn.bfloat16
        if self.output_folded:
            dtype = ttnn.float32
        projected = ttnn.linear(
            value, self.w, bias=self.b, transpose_b=True, core_grid=self.grid,
            compute_kernel_config=self.compute_config, memory_config=scratch, activation=activation,
            dtype=dtype,
            optional_output_tensor=None if standalone_elu else destination,
        )
        # The next layer reads its own step view of the full sequence.
        return (ttnn.elu(projected, memory_config=ttnn.DRAM_MEMORY_CONFIG, output_tensor=destination)
                if standalone_elu else projected)


    def input_adjoint(self, grad, output, value, step, needs_input, *, scratch=None,
                      gated=False, gate_destination=None, gate_activation=None):
        gradient_slot = self.gradient_slot(step) if self.elu else None
        if self.output_folded:
            grad = ttnn.typecast(grad, ttnn.bfloat16)
        if not gated and self.elu_gradient_ops is not None and output.dtype == ttnn.bfloat16:
            grad = ttnn.multiply(grad, output, input_tensor_b_activations=self.elu_gradient_ops,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG, output_tensor=gradient_slot)
        elif self.elu and not gated:
            fused = (d.fused_elu_adjoint(grad, output, gradient_slot)
                     if os.environ.get("BLINKMIMIC_FUSED_SEQUENCE_ELU_ADJOINT", "1") == "1" else None)
            if fused is not None:
                grad = fused
            else:
                use_l1 = output.shape[2] * output.shape[3] * 2 <= self.l1_scratch_bytes
                activation_memory = ttnn.L1_MEMORY_CONFIG if use_l1 else ttnn.DRAM_MEMORY_CONFIG
                activation_value = (ttnn.typecast(output, ttnn.bfloat16)
                                    if output.dtype == ttnn.bfloat8_b else output)
                slope = ttnn.add(ttnn.minimum(activation_value, 0.0, memory_config=activation_memory),
                                 1.0, memory_config=activation_memory)
                grad = ttnn.multiply(grad, slope, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     output_tensor=gradient_slot)
        if self.trainable:
            self.tape.append((value, grad, step))
        dx = None
        if gate_destination is not None:
            from . import resident_decoder_elu

            return resident_decoder_elu.run(grad, self.w, gate_activation, gate_destination)
        if needs_input:
            scratch = self.input_grad_l1 if scratch is None else scratch
            dx = ttnn.matmul(
                grad, self.w, dtype=ttnn.bfloat16, core_grid=self.grid, compute_kernel_config=self.compute_config,
                memory_config=scratch.memory_config() if scratch is not None else ttnn.DRAM_MEMORY_CONFIG,
                optional_output_tensor=scratch,
            )
        return dx

    def __call__(self, x, *, step=None, destination=None):
        def backward(grad, output, values, active):
            return (self.input_adjoint(grad, output, values[0], step, active[0]), None, None)

        # The parameter dependencies keep a graph node even if x is a leaf
        # constant. Their gradients are finalized after input-gradient BPTT.
        return d.op(lambda value, *_: self.project(value, destination), backward, x, self.weight, self.bias)

    def accumulate(self):
        if not self.tape:
            return
        inputs, gradients, steps = zip(*reversed(self.tape), strict=True)
        self.tape.clear()

        def operands(root, values):
            # A skipped step, or a producer that used the ordinary path,
            # falls back to the original concatenation.
            if root is not None and root.shape[2] == len(values) * self.sequence_batch and all(
                    step == i and value.buffer_address() == ttnn.narrow(
                        root, 2, i * self.sequence_batch, self.sequence_batch).buffer_address()
                    for i, (step, value) in enumerate(zip(steps, values, strict=True))):
                return root
            return values[0] if len(values) == 1 else ttnn.concat(values, dim=2)

        x, dy = operands(self.input_root, inputs), operands(self.gradient_root, gradients)
        dw = ttnn.matmul(dy, x, transpose_a=True, dtype=ttnn.float32, core_grid=self.grid,
                         compute_kernel_config=self.config)
        if self.history_layout:
            dw = resident_history.remap_weight(dw, to_aligned=False)
        self.weight.add_grad(dw)
        bias_adjoint = None
        if (os.environ.get("BLINKMIMIC_DIRECT_BF16_BIAS_ADJOINT", "0") == "1"
                and dy.dtype == ttnn.bfloat16 and dy.shape[2] % 32 == 0
                and dy.layout == ttnn.TILE_LAYOUT and dy.device().arch() == ttnn.Arch.BLACKHOLE
                and dy.memory_config() == ttnn.DRAM_MEMORY_CONFIG):
            try:
                from ._blinkmimic_norm import bias_adjoint
            except ImportError:
                pass
        db = bias_adjoint(dy) if bias_adjoint is not None else None
        if db is None and os.environ.get("BLINKMIMIC_FUSED_BF16_BIAS_SUM", "1") == "1":
            from .resident_bias_reduce import sum_bf16

            db = sum_bf16(dy)
        if db is None:
            db = ttnn.sum(ttnn.typecast(dy, ttnn.float32), dim=2, keepdim=True)
        self.bias.add_grad(db)


def decoder_chain(x, layers, step, *, history_projection=None):
    """Keep intermediate input adjoints in L1 for one decoder backward node."""
    saved = []
    parameters = tuple(parameter for layer in layers for parameter in (layer.weight, layer.bias))

    def forward(value, *_):
        for i, layer in enumerate(layers):
            next_slot = layers[i + 1].input_slot(step) if i + 1 < len(layers) else None
            if layer.placed_tail is not None and next_slot is not None:
                from . import placed_decoder

                w1, w2, cached = layer.placed_tail
                program, _ = placed_decoder.make(
                    value, w1, layer.b, w2, layers[-1].b, multicast=True, save_tape=True,
                    consumers=2, block=1, stream_input=True, batched_k=True, prefetch=True,
                    prepared_weights=cached, tape_destination=next_slot,
                )
                output, activated = program()
                saved.extend(((value, activated), (activated, output)))
                return output
            projected = (history_projection(value) if i == 0 and history_projection is not None
                         else layer.project(value, next_slot))
            saved.append((value, projected))
            value = projected
        return value

    def backward(gradient, _output, _values, active):
        # No other graph branch executes between these VJPs. The scratch
        # never becomes a graph gradient, and the parameter tape stays in DRAM.
        from . import resident_decoder_elu

        gated = False
        for i in range(len(layers) - 1, -1, -1):
            value, output = saved[i]
            layer = layers[i]
            activation = target = None
            if i and layers[i - 1].elu and layers[i - 1].elu_gradient_ops is None:
                activation = saved[i - 1][1]
                candidate = layers[i - 1].gradient_slot(step)
                if resident_decoder_elu.supported(gradient, layer.w, activation, candidate):
                    target = candidate
            gradient = layer.input_adjoint(
                gradient, output, value, step, i > 0 or active[0],
                scratch=layer.decoder_input_grad if i else None, gated=gated,
                gate_destination=target, gate_activation=activation,
            )
            gated = target is not None
        return (gradient, *(None for _ in parameters))

    decoded = d.op(forward, backward, d.cast(x, ttnn.bfloat16), *parameters)
    return d.cast(decoded, ttnn.float32, gradient_destination=layers[-1].gradient_slot(step))


def transpose(r):
    return tuple(r[i * 3 + j] for j in range(3) for i in range(3))


def dot(a, b):
    return d.mac(a[2], b[2], d.mac(a[1], b[1], d.mul(a[0], b[0])))


def mv(r, v):
    if not isinstance(v, tuple) and products.supported(r) and v.shape()[:-1] == r[0].shape()[:-1]:
        return products.matvec(r, v)
    cols = v if isinstance(v, tuple) else d.components(v)
    return d.cat(*(dot(r[i:i + 3], cols) for i in (0, 3, 6)))


def rotate_pair(rotation, first, second):
    if os.environ.get("BLINKMIMIC_ACTOR_PAIR_ROTATIONS") == "1" and products.supported(rotation):
        a, b = (value if isinstance(value, tuple) else d.components(value) for value in (first, second))
        rhs = tuple(value for pair in zip(a, b, strict=True) for value in pair)
        if products.supported((*rotation, *rhs)):
            packed = products.product(rotation, rhs, 3, 3, 2)
            return d.cat(*packed[::2]), d.cat(*packed[1::2])
    return mv(rotation, first), mv(rotation, second)


def mm(r, s):
    if products.supported((*r, *s)):
        return products.product(r, s, 3, 3, 3)
    st = transpose(s)
    return tuple(dot(r[i:i + 3], st[j:j + 3]) for i in (0, 3, 6) for j in (0, 3, 6))


def heading(r):
    if os.environ.get("BLINKMIMIC_FUSED_HEADING") == "1" and resident_heading.supported(r[0], r[3]):
        return resident_heading.normalize(r[0], r[3])
    norm = d.reciprocal(d.sqrt(d.add(d.add(d.square(r[0]), d.square(r[3])), 1e-9)))
    return d.mul(r[0], norm), d.mul(r[3], norm)


def heading_vector(c, s, v, *, sine_sign=1):
    from . import resident_yaw

    fused = resident_yaw.vector(c, s, v, sine_sign=sine_sign) if not isinstance(v, tuple) else None
    if fused is not None:
        return fused
    x, y, z = d.components(v)
    rotated = resident_yaw.rotate(c, s, (x,), (y,), sine_sign=sine_sign)
    if rotated is not None:
        return d.cat(*rotated, z)
    if sine_sign < 0:
        s = d.mul(s, -1)
    if os.environ.get("BLINKMIMIC_FUSE_RECURRENT_GEOMETRY") == "1" and products.supported((c, s, x, y)):
        xy = products.product((c, d.mul(s, -1), s, c), (x, y), 2, 2, 1)
        return d.cat(*xy, z)
    return d.cat(d.mac(s, d.mul(y, -1), d.mul(c, x)), d.mac(s, x, d.mul(c, y)), z)


def heading_matrix(c, s, r, columns=3, *, sine_sign=1):
    from . import resident_yaw

    rotated = resident_yaw.rotate(c, s, r[:columns], r[3:3 + columns], sine_sign=sine_sign)
    if rotated is not None:
        return (*rotated, *r[6:6 + columns])
    if sine_sign < 0:
        s = d.mul(s, -1)
    xy = (*r[:columns], *r[3:3 + columns])
    if os.environ.get("BLINKMIMIC_FUSE_RECURRENT_GEOMETRY") == "1" and products.supported((c, s, *xy)):
        rotated = products.product((c, d.mul(s, -1), s, c), xy, 2, 2, columns)
        return (*rotated, *r[6:6 + columns])
    x = [d.mac(s, d.mul(r[i + 3], -1), d.mul(c, r[i])) for i in range(columns)]
    y = [d.mac(s, r[i], d.mul(c, r[i + 3])) for i in range(columns)]
    return (*x, *y, *r[6:6 + columns])


def six_product(r, s):
    if products.supported((*r, *s)):
        columns = tuple(s[i] for i in (0, 1, 3, 4, 6, 7))
        return d.cat(*products.product(r, columns, 3, 3, 2))
    st = transpose(s)
    return d.cat(*(dot(r[i:i + 3], st[j:j + 3]) for i in (0, 3, 6) for j in (0, 3)))


def exp_rotation(v):
    if v.shape()[2] % 32 == 0:
        return rodrigues(v)
    x, y, z = d.components(v)
    theta2 = d.sum_dim(d.square(v), 3)
    theta = d.sqrt(d.add(theta2, 1e-12))
    a = d.div(d.sin(theta), theta)
    half = d.mul(theta, 0.5)
    # Rodrigues with 1-cos(theta) expressed as 2*sin(theta/2)^2
    # and K² = vvᵀ - ||v||²I.
    b = d.mul(d.square(d.div(d.sin(half), half)), 0.5)
    bx, by, bz = (d.mul(b, k) for k in (x, y, z))
    ax, ay, az = (d.mul(a, k) for k in (x, y, z))
    xy, xz, yz = d.mul(bx, y), d.mul(bx, z), d.mul(by, z)
    diagonal = d.sub(d.mul(theta2, b), 1)
    diagonal = d.mul(diagonal, -1)
    return (d.mac(bx, x, diagonal), d.sub(xy, az), d.add(xz, ay),
            d.add(xy, az), d.mac(by, y, diagonal), d.sub(yz, ax),
            d.sub(xz, ay), d.add(yz, ax), d.mac(bz, z, diagonal))


def log_rotation(r, component_axis=3):
    from . import resident_rotation_quaternion

    fused = resident_rotation_quaternion.convert(r)
    if fused is not None:
        return d.cat(*resident_rotation_quaternion.log(fused), dim=component_axis)
    # Select the largest quaternion component for conditioning near pi.
    a, b, c, e, f, g, h, i, j = r
    x, y, z = d.sub(i, g), d.sub(c, h), d.sub(e, b)
    offxy, offxz, offyz = d.add(b, e), d.add(c, h), d.add(g, i)
    args = [(None, x, y, z), (x, None, offxy, offxz),
            (y, offxy, None, offyz), (z, offxz, offyz, None)]
    radicands = (
        d.add(d.add(d.add(a, f), j), 1),
        d.add(d.sub(d.sub(a, f), j), 1),
        d.add(d.sub(d.sub(f, a), j), 1),
        d.add(d.sub(d.sub(j, a), f), 1),
    )
    candidates = []
    for radicand, terms in zip(radicands, args, strict=True):
        pivot = d.mul(d.sqrt(d.clip(radicand, 1e-10, 8.0)), 0.5)
        denom = d.mul(pivot, 4)
        candidates.append((pivot, d.cat(*(pivot if v is None else d.div(v, denom) for v in terms), dim=component_axis)))
    best, quat = candidates[0]
    for pivot, candidate in candidates[1:]:
        mask = ttnn.gt(d.raw(pivot), d.raw(best))
        best, quat = d.select(mask, pivot, best), d.select(mask, candidate, quat)
    w, vector = d.split(quat, 1, 3, dim=component_axis)
    sign = ttnn.where(ttnn.lt(d.raw(w), 0.0), -1.0, 1.0)
    vector = d.mul(vector, d.leaf(sign))
    w = d.absval(w)
    norm = d.sqrt(d.add(d.sum_dim(d.square(vector), component_axis), 1e-12))
    dominant = ttnn.le(d.raw(norm), d.raw(w))
    # atan2(norm, w) for nonnegative arguments, without division by zero.
    small = d.atan(d.div(norm, d.clip(w, 1e-12, 8.0)))
    large = d.mul(d.sub(d.atan(d.div(w, norm)), np.pi / 2), -1)
    return d.mul(vector, d.div(d.mul(d.select(dominant, small, large), 2), norm))


def invariant_fields(state, yaw=None, velocity=None):
    p, r, v, w, q, qd = state
    rt = transpose(r)
    c, s = heading(r) if yaw is None else yaw
    body_v, body_w = rotate_pair(rt, v, w) if velocity is None else velocity
    height = p[2] if isinstance(p, tuple) else d.take(p, 2, 3)
    return (height, *heading_matrix(c, s, r, columns=2, sine_sign=-1), body_v, body_w, q, qd)


def invariant(state, yaw=None, velocity=None):
    return d.cat(*invariant_fields(state, yaw, velocity))


def relative_rotation_error(r_transpose, predicted):
    rows = r_transpose[0].shape()[2]
    if rows % 1024 == 0 and os.environ.get("BLINKMIMIC_PACK_WORLD_ROTATION", "0") == "1":
        def pack(matrix):
            return d.split(d.pack_fields(d.cat(*matrix)), *([1] * 9), dim=0)

        packed = log_rotation(mm(pack(r_transpose), pack(predicted)), component_axis=0)
        return d.unpack_fields(packed)
    return log_rotation(mm(r_transpose, predicted))


def state_error(predicted, target):
    p, r, v, w, q, qd = target
    ph, rh, vh, wh, qh, qdh = predicted
    rt = transpose(r)
    c, s = heading(r)
    dv, dw = rotate_pair(rt, d.sub(vh, v), d.sub(wh, w))
    return d.cat(heading_vector(c, s, d.sub(ph, p), sine_sign=-1), relative_rotation_error(rt, rh),
                 dv, dw, d.sub(qh, q), d.sub(qdh, qd))


def unpack_state(state, joints):
    p, r, v, w, q, qd = d.split(state, 3, 9, 3, 3, joints, joints)
    return p, d.components(r), v, w, q, qd


def placed_kinematic_affine(fields, a, b):
    raw = tuple(map(d.raw, fields))
    shape = raw[0].shape
    if not all(
        tuple(value.shape)[:3] == tuple(shape)[:3] and 0 < value.shape[3] <= 32
        and value.dtype == ttnn.float32 and value.layout == ttnn.TILE_LAYOUT
        and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG for value in raw
    ):
        return None
    constants = tuple(int(bits) for bits in np.asarray((a, b, a + b), dtype=np.float32).view(np.uint32))
    forward_shapes = tuple(raw[index].shape for index in (0, 0, 2, 2, 4, 6))
    result = resident_heading.run_tiles(raw, 6, "resident_kinematic_affine.cpp", (0,),
                                        full_dest=True, core_data=constants, output_shapes=forward_shapes, split_rows=True)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(x.get_requires_grad() for x in fields):
        return tuple(map(d.leaf, result))
    outputs = tuple(map(ttml.autograd.create_tensor, result))

    def backward():
        gradients = tuple(output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
                          for output, value in zip(outputs, result, strict=True))
        gradients = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                          if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in gradients)
        backward_shapes = tuple(raw[index].shape for index in (0, 1, 2, 3, 6, 7))
        gv, gdv, gw, gdw, gqd, gdqd = resident_heading.run_tiles(
            gradients, 6, "resident_kinematic_affine.cpp", (1,),
            full_dest=True, core_data=constants, output_shapes=backward_shapes, split_rows=True,
        )
        adjoints = (gv, gdv, gw, gdw, gradients[4], gradients[4], gqd, gdqd)
        for field, adjoint in zip(fields, adjoints, strict=True):
            if field.get_requires_grad():
                field.add_grad(adjoint)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links(fields))
    for output in outputs:
        output.set_node(node)
    return outputs


class World:
    def __init__(self, state, joints, structured, dt=0.02):
        self.net = MLP(state, "net", ttml.ops.unary.silu, layernorm=True)
        self.joints, self.structured, self.dt = joints, structured, dt
        self.input_norm = Normalizer(state, "in_norm")
        self.output_norm = Normalizer(state, "out_norm", eps=1e-4)
        self.increment_norm = Normalizer(state, "inc_norm", eps=1e-4)

    def inputs(self, state, action, xi, yaw=None, velocity=None, *, flat=False):
        if flat:
            return d.cat(*invariant_fields(state, yaw, velocity), action, xi)
        return d.cat(invariant(state, yaw, velocity), action, xi)

    def drift(self, state, v1, w1, qd1, yaw=None):
        _, r, v, w, _, qd = state
        a, b = self.dt * 0.375, self.dt * 0.625
        c, s = heading(r) if yaw is None else yaw
        return (heading_vector(c, d.mul(s, -1), d.add(d.mul(v, a), d.mul(v1, b))),
                mv(transpose(r), d.add(d.mul(w, a), d.mul(w1, b))),
                d.add(d.mul(qd, a), d.mul(qd1, b)))

    def integrate(self, state, delta, yaw=None, *, tape_destinations=None, delta_affine=(), gradient_slot=None):
        p, r, v, w, q, qd = state
        placed_motion = (self.structured and delta.shape()[2] % 32 == 0 and products.supported(r)
                         and os.environ.get("BLINKMIMIC_FUSE_MOTION_STEP") == "1")
        mixed = bool(delta_affine) and d.raw(delta).dtype == ttnn.bfloat16
        packed = (placed_motion and self.joints == 29
                  and os.environ.get("BLINKMIMIC_NATIVE_DELTA") == "1"
                  and resident_delta.supported(d.raw(delta), native_bf16=mixed))
        fused_joints = packed and os.environ.get("BLINKMIMIC_NATIVE_JOINTS") == "1"
        a, b = self.dt * 0.375, self.dt * 0.625
        rotation_out, joints_out, motion_out = tape_destinations if tape_destinations is not None else ((), (), ())
        if delta_affine and not packed:
            delta = d.mac(d.cast(delta, ttnn.float32, gradient_destination=gradient_slot), *delta_affine)
        if packed:
            planes = (resident_delta.unpack(delta, (q, qd), constants=(a, b), destinations=joints_out,
                                            affine=delta_affine, gradient_slot=gradient_slot)
                      if fused_joints else resident_delta.unpack(delta, affine=delta_affine, gradient_slot=gradient_slot))
            dp, angle, dv, dw = planes[:3], planes[3:6], planes[6:9], planes[9:12]
            dq, dqd = planes[12:]
        else:
            dp, angle, dv, dw, dq, dqd = d.split(delta, 3, 3, 3, 3, self.joints, self.joints)
        c, s = heading(r) if yaw is None else yaw
        if placed_motion:
            glue = (os.environ.get("BLINKMIMIC_FUSED_MOTION_ROTATION", "1") == "1"
                    and os.environ.get("BLINKMIMIC_ROTATION_FACE_SHARDS") == "1"
                    and os.environ.get("BLINKMIMIC_ROTATION_FACE_MATH") == "1")
            motion = motion_step(r, dv, dw, v, w, p, dp, angle, (c, s), a, b, destinations=motion_out,
                                 rotation_destinations=rotation_out if glue else None)
            if motion is not None:
                if glue:
                    motion, next_rotation = motion
                v1, w1, p1 = motion[:3], motion[3:6], motion[9:12]
                if not motion_out:
                    v1, w1, p1 = (d.cat(*planes) for planes in (v1, w1, p1))
                if not glue:
                    angle_parts = motion[6:9]
                    next_rotation = placed_rotation(r, angle_parts, tuple(map(d.raw, angle_parts)), destinations=rotation_out)
                q1, qd1 = (dq, dqd) if fused_joints else joint_step((q, dq, qd, dqd), a, b, destinations=joints_out)
                return p1, next_rotation, v1, w1, q1, qd1
        if packed:
            if delta_affine:
                delta = d.mac(d.cast(delta, ttnn.float32, gradient_destination=gradient_slot), *delta_affine)
            dp, angle, dv, dw, dq, dqd = d.split(delta, 3, 3, 3, 3, self.joints, self.joints)
        if isinstance(p, tuple) or isinstance(v, tuple) or isinstance(w, tuple):
            p, v, w = (d.cat(*field) if isinstance(field, tuple) else field for field in (p, v, w))
            state = p, r, v, w, q, qd
        dv_world, dw_world = rotate_pair(r, dv, dw)
        affine = None
        if self.structured and os.environ.get("BLINKMIMIC_FUSE_KINEMATIC_AFFINE") == "1":
            affine = placed_kinematic_affine((v, dv_world, w, dw_world, q, dq, qd, dqd),
                                            self.dt * 0.375, self.dt * 0.625)
        if affine is None:
            v1, w1, qd1 = d.add(v, dv_world), d.add(w, dw_world), d.add(qd, dqd)
            if self.structured:
                gp, gr, gq = self.drift(state, v1, w1, qd1, (c, s))
                dp, angle, dq = d.add(dp, gp), d.add(angle, gr), d.add(dq, gq)
            q1 = d.add(q, dq)
        else:
            v1, drift_v, w1, drift_w, q1, qd1 = affine
            dp = d.add(dp, heading_vector(c, d.mul(s, -1), drift_v))
            angle = d.add(angle, mv(transpose(r), drift_w))
        if (os.environ.get("BLINKMIMIC_PLACE_ROTATION") == "1" and angle.shape()[2] % 32 == 0
                and products.supported(r)):
            next_rotation = rodrigues(angle, r)
        else:
            next_rotation = mm(r, exp_rotation(angle))
        return d.add(p, heading_vector(c, s, dp)), next_rotation, v1, w1, q1, qd1

    def prepare(self, *, actor=False, recurrent_rows=None):
        affine = self.input_norm.affine()
        if os.environ.get("BLINKMIMIC_FUSE_WORLD_NORMALIZE") == "1":
            mean, scale = affine
            affine = (mean, scale, d.mul(d.mul(mean, scale), -1.0))
        layers = self.net.prepare(actor=actor, recurrent_rows=recurrent_rows)
        std = self.output_norm.std()
        fold = os.environ.get("BLINKMIMIC_FOLD_WORLD_AFFINE", "off")
        if actor and recurrent_rows == 1280 and len(affine) == 3:
            first, last = layers[0], layers[-1]
            if fold in ("input", "both") and not first.trainable and not first.bfp8:
                first.fold_input_affine(affine[1], affine[2])
            if fold in ("output", "both") and not last.trainable and not last.bfp8:
                last.fold_output_affine(std, self.output_norm.mean)
        return layers, affine, std

    def step(self, state, action, xi, prepared=None, *, velocity=None, tape_destinations=None, step=None):
        layers, affine, std = prepared if prepared is not None else (None, None, None)
        yaw = heading(state[1]) if os.environ.get("BLINKMIMIC_SHARE_TIMESTEP_HEADING") == "1" else None
        flat = (layers and layers[0].actor and state[4].shape()[2] == 1280 and self.joints == 29
                and os.environ.get("BLINKMIMIC_FLAT_WORLD_INPUT", "0") == "1")
        features = self.inputs(state, action, xi, yaw, velocity, flat=flat)
        inp = features if layers and layers[0].input_folded else self.input_norm.normalize(features, affine)
        restore = (affine is not None and len(affine) == 3 and not layers[-1].output_folded
                   and os.environ.get("BLINKMIMIC_FUSED_DELTA_AFFINE", "1") == "1"
                   and resident_delta.affine_supported(std, self.output_norm.mean))
        native = restore and os.environ.get("BLINKMIMIC_FUSED_DELTA_BF16", "1") == "1"
        output = self.net(inp, layers, step=step, native_output=native)
        if layers and layers[-1].output_folded:
            delta = output
        elif affine is not None and len(affine) == 3:
            if restore:
                slot = layers[-1].gradient_slot(step) if native else None
                return self.integrate(state, output, yaw, tape_destinations=tape_destinations,
                                      delta_affine=(std, self.output_norm.mean), gradient_slot=slot)
            delta = d.mac(output, std, self.output_norm.mean)
        else:
            delta = self.output_norm.restore(output, std)
        return self.integrate(state, delta, yaw, tape_destinations=tape_destinations)

    def update_norms(self, state, target, action, xi):
        inc = state_error(target, state)
        self.input_norm.update(self.inputs(state, action, xi))
        self.increment_norm.update(inc)
        if self.structured:
            dp, angle, dv, dw, dq, dqd = d.split(inc, 3, 3, 3, 3, self.joints, self.joints)
            gp, gr, gq = self.drift(state, target[2], target[3], target[5])
            inc = d.cat(d.sub(dp, gp), d.sub(angle, gr), dv, dw, d.sub(dq, gq), dqd)
        self.output_norm.update(inc)


class Policy:
    def __init__(self, state, ref_offset, hist):
        self.encoder = MLP(state, "enc", d.elu)
        self.decoder = MLP(state, "dec", d.elu)
        self.obs_norm = Normalizer(state, "obs_norm")
        self.goal_norm = Normalizer(state, "goal_norm")
        self.ref_offset, self.hist = ref_offset, hist
        if ref_offset is not None:
            self.q0 = upload(state["ref_q0"])
            self.alpha = upload(state["ref_alpha"])

    def encode(self, goal):
        return d.tanh(self.encoder(self.goal_norm.normalize(goal, output_dtype=ttnn.bfloat16)))

    def uses_native_history(self, batch):
        return (os.environ.get("BLINKMIMIC_NATIVE_HISTORY", "1") == "1" and batch >= 1024 and batch % 32 == 0
                and self.hist == 10 and self.obs_norm.mean.shape()[3] == 99
                and self.encoder.blocks[-1][0].shape()[2] == 32
                and d.context().get_device().arch() == ttnn.Arch.BLACKHOLE)

    def pack_observation(self, normalized):
        if self.uses_native_history(normalized.shape()[2]):
            return d.cast(normalized, ttnn.bfloat16)
        # The ring reuses this observation at up to ten consecutive steps.
        # Untilize it once and retain the compact BF16 sticks.
        memory = ttnn.L1_MEMORY_CONFIG if normalized.shape()[2] <= 256 else ttnn.DRAM_MEMORY_CONFIG
        return d.layout(d.cast(normalized, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT, memory)

    def reference_action(self, goal):
        q = d.take(goal, self.ref_offset, self.ref_offset + self.q0.shape()[3])
        return d.div(d.sub(q, self.q0), self.alpha)

    def decode(self, normalized_history, goal, latent, prepared=None, packed=False, residual=None, *,
               step=None, action_destination=None):
        history_projection = None
        if packed and self.uses_native_history(latent.shape()[2]):
            layer = prepared[0] if prepared is not None else None
            destination = layer.input_slot(step) if layer is not None else None
            fields = (d.cast(latent, ttnn.bfloat16), *normalized_history)
            deferred = None
            if step is not None and prepared is not None and len(prepared) > 1:
                deferred = resident_history.deferred_projection(fields, layer, prepared[1], step)
            if deferred is not None:
                decoder_input, history_projection = deferred
            else:
                decoder_input = resident_history.assemble(
                    fields, destination=destination, tile_aligned=layer is not None and layer.history_layout,
                )
        elif packed:
            memory = ttnn.L1_MEMORY_CONFIG if latent.shape()[2] <= 256 else ttnn.DRAM_MEMORY_CONFIG
            latent = self.pack_observation(latent)
            packed_input = d.cat(latent, *normalized_history, memory=memory)
            decoder_input = d.layout(packed_input, ttnn.TILE_LAYOUT, memory)
        else:
            decoder_input = d.cat(latent, *normalized_history)
        return self.decode_input(decoder_input, goal, prepared, residual, step=step,
                                 action_destination=action_destination, history_projection=history_projection)

    def decode_input(self, decoder_input, goal, prepared=None, residual=None, *,
                     step=None, action_destination=None, history_projection=None):
        action = self.decoder(decoder_input, prepared, step=step, history_projection=history_projection)
        if self.ref_offset is not None:
            action = d.add(action, self.reference_action(goal) if residual is None else residual,
                           destination=action_destination)
        return action

    def __call__(self, history, goal, latent=None):
        z = self.encode(goal) if latent is None else latent
        affine = self.obs_norm.affine()
        return self.decode(tuple(self.obs_norm.normalize(obs, affine) for obs in history), goal, z)


class Critic:
    def __init__(self, state):
        self.net = MLP(state, "net", d.elu)
        self.norm = Normalizer(state, "norm")

    def __call__(self, features):
        return self.net(self.norm.normalize(features))
