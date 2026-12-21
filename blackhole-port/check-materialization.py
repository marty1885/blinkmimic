"""Check gradient producers and consumers against the decomposed Blackhole paths."""

import os

import torch
import ttnn

from blinkmimic import resident_delta, resident_ops as d
from blinkmimic.resident_bias_reduce import sum_bf16
from blinkmimic.resident_model import Policy, upload


def equal(a, b):
    actual, expected = ttnn.to_torch(a).contiguous(), ttnn.to_torch(b).contiguous()
    assert actual.dtype == expected.dtype
    bits = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
    torch.testing.assert_close(actual.view(bits), expected.view(bits), atol=0, rtol=0)


def check_delta(random):
    rows = 1280
    increments = random(rows, 70)
    position, rate = (random(rows, 29) for _ in range(2))
    scale = upload(random(1, 70).abs() + 0.1)
    mean = upload(random(1, 70))
    upstream = d.raw(upload(random(rows, 70)))
    for integrated in (False, True):
        def evaluate(fused):
            value = upload(increments, dtype=ttnn.bfloat16, trainable=True)
            joints = tuple(upload(x, trainable=True) for x in (position, rate)) if integrated else ()
            constants = (0.0075, 0.0125) if integrated else ()
            destination = ttnn.empty_like(d.raw(value)) if fused else None
            fields = (resident_delta.unpack(value, joints, constants=constants, affine=(scale, mean),
                                            gradient_slot=destination) if fused else
                      resident_delta.unpack(d.mac(d.cast(value, ttnn.float32), scale, mean), joints, constants=constants))
            joined = d.cat(*fields)
            joined.set_grad(upstream)
            joined.backward()
            if fused:
                assert value.get_grad().buffer_address() == destination.buffer_address()
            results = (*map(d.raw, fields), value.get_grad(), *(x.get_grad() for x in joints))
            d.context().reset_graph()
            return results

        for reference, fused in zip(evaluate(False), evaluate(True), strict=True):
            equal(reference, fused)


def check_bias(random):
    for rows, width in ((16384, 70), (40960, 29), (40960, 1024), (40960, 2048)):
        gradient = d.raw(upload(random(rows, width), dtype=ttnn.bfloat16))
        expected = ttnn.sum(ttnn.typecast(gradient, ttnn.float32), dim=2, keepdim=True)
        equal(expected, sum_bf16(gradient))


def check_decoder(random):
    ck = torch.load("logs/bh-real/full-40/last.pt", map_location="cpu", weights_only=False)
    state = {key: value.detach().numpy() for key, value in ck.get("pi_live", ck["pi"]).items()}
    rows = 1280
    width = state["dec.0.weight"].shape[1]
    outputs = state[sorted(k for k in state if k.startswith("dec.") and k.endswith(".weight"))[-1]].shape[0]
    data, seed = random(rows, width), d.raw(upload(random(rows, outputs)))

    def evaluate(l1):
        os.environ["BLINKMIMIC_FUSED_DECODER_VJP_CHAIN"] = "1" if l1 else "0"
        decoder = Policy(state, None, ck["args"]["hist"]).decoder
        layers = decoder.prepare(actor=True, recurrent_rows=rows)
        for i, layer in enumerate(layers):
            layer.allocate_sequence(rows, 1, decoder_scratch=i > 0)
        assert (layers[1].decoder_input_grad is not None) == l1
        value = upload(data, dtype=ttnn.bfloat16, trainable=True)
        result = decoder(value, layers, step=0)
        result.set_grad(seed)
        result.backward()
        for layer in layers:
            layer.accumulate()
        outputs_and_grads = (d.raw(result), value.get_grad(), *(p.get_grad() for p in decoder.parameters.values()))
        d.context().reset_graph()
        return outputs_and_grads

    for expected, actual in zip(evaluate(False), evaluate(True), strict=True):
        equal(expected, actual)


def main():
    ctx = d.context()
    ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
    rng = torch.Generator().manual_seed(213)
    def random(rows, width):
        return torch.randn(rows, width, generator=rng)
    try:
        check_delta(random)
        check_bias(random)
        check_decoder(random)
        print("Direct BF16 delta, FP32 bias accumulation, and L1 decoder gradients match exactly.")
    finally:
        ctx.close_device()


if __name__ == "__main__":
    main()
