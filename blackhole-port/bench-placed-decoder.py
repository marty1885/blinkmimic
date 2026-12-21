"""Trace the real two-layer decoder tail, including its optional training tape."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
import ttnn

from blinkmimic import placed_decoder
from blinkmimic import resident_ops as d
from blinkmimic.resident_trace import Trace


def benchmark(device, mode):
    grid = device.compute_with_storage_grid_size()
    placement = ttnn.CoreGrid(x=grid.x, y=grid.y)
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    ck = torch.load("logs/bh-real/full-40/last.pt", map_location="cpu", weights_only=False)
    weights = ck.get("pi_live", ck["pi"])
    rng = torch.Generator().manual_seed(61)

    def upload(x):
        return ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=ttnn.bfloat16,
                               layout=ttnn.TILE_LAYOUT, device=device)

    x = upload(torch.randn((1280, 512), generator=rng))
    w1, w2 = (upload(weights[f"dec.{i}.weight"].T.contiguous()) for i in (6, 8))
    b1, b2 = (upload(weights[f"dec.{i}.bias"].view(1, -1)) for i in (6, 8))
    mem = ttnn.DRAM_MEMORY_CONFIG

    def stock():
        mid = ttnn.linear(x, w1, bias=b1, core_grid=placement, compute_kernel_config=config,
                          memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16)
        mid = ttnn.elu(mid, memory_config=mem)
        end = ttnn.linear(mid, w2, bias=b2, core_grid=placement, compute_kernel_config=config,
                          memory_config=mem, dtype=ttnn.bfloat16)
        return end, mid

    def stock_epilogue():
        mid = ttnn.linear(x, w1, bias=b1, core_grid=placement, compute_kernel_config=config,
                          memory_config=mem, dtype=ttnn.bfloat16,
                          activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SELU, 1.0, 1.0))
        end = ttnn.linear(mid, w2, bias=b2, core_grid=placement, compute_kernel_config=config,
                          memory_config=mem, dtype=ttnn.bfloat16)
        return end, mid

    def timed(call):
        end, tape = call()
        end = ttnn.to_torch(end).float()
        tape = ttnn.to_torch(tape).float() if tape is not None else None
        def group():
            for _ in range(4 if mode == "profile" else 32):
                call()
        group()
        trace = Trace(group)
        trace.armed = True
        try:
            trace()
            ttnn.synchronize_device(device)
            times = []
            for _ in range(3 if mode == "profile" else 20):
                start = perf_counter()
                trace()
                ttnn.synchronize_device(device)
                times.append((perf_counter() - start) * 1e6 / (4 if mode == "profile" else 32))
            return end, tape, median(times[4:] if mode != "profile" else times)
        finally:
            trace.close()

    if mode == "replay":
        run, _ = placed_decoder.make(
            x, w1, b1, w2, b2, multicast=True, save_tape=True, consumers=2,
            cache_weights=True, block=1, stream_input=True, batched_k=True, prefetch=True,
        )
        run()
        ttnn.synchronize_device(device)
        captured = []
        trace = Trace(lambda: captured.extend(run()))
        trace.armed = True
        try:
            trace()
            for attempt in range(4):
                new_input = upload(torch.randn((1280, 512), generator=rng))
                ttnn.copy(new_input, x)
                trace()
                actual, tape = (ttnn.to_torch(t).float() for t in captured)
                expected, expected_tape = (ttnn.to_torch(t).float() for t in stock())
                error = ((actual - expected).norm() / expected.norm()).item()
                tape_error = ((tape - expected_tape).norm() / expected_tape.norm()).item()
                print(json.dumps({"replay": attempt, "relative_l2": error, "tape_relative_l2": tape_error}), flush=True)
                assert error < 0.01 and tape_error < 0.01
        finally:
            trace.close()
        return

    if mode == "counters":
        for name, call in (
            ("stock", stock),
            ("routed", placed_decoder.make(x, w1, b1, w2, b2, multicast=True, save_tape=True,
                                          consumers=2, cache_weights=True, block=1, stream_input=True, batched_k=True, prefetch=True)[0]),
        ):
            ttnn.synchronize_device(device)
            print(json.dumps({"marked_sample": name}), flush=True)
            for _ in range(4):
                call()
                ttnn.synchronize_device(device)
        return

    reference, reference_tape, us = timed(stock)
    print(json.dumps({"mode": "stock", "usec": us}), flush=True)
    if mode in ("block", "sweep", "prefetch"):
        value, _, latency = timed(stock_epilogue)
        print(json.dumps({"mode": "stock_epilogue", "usec": latency,
                          "relative_l2": ((value-reference).norm()/reference.norm()).item()}), flush=True)
    if mode == "check":
        variants = [(False, True, 3, False, 4, False)]
    elif mode == "profile":
        variants = [(True, True, 2, True, 1, False), (True, True, 2, True, 1, True)]
    elif mode == "prefetch":
        variants = [(True, True, 2, True, 1, True), (True, True, 3, True, 1, True)]
    elif mode == "block":
        variants = [(True, True, 2, True, block, True) for block in (1, 2, 4)]
    else:
        variants = [
            (True, True, 2, True, 1, False),
            (True, True, 2, True, 1, True),
            (True, True, 2, True, 2, True),
            (True, True, 3, True, 1, True),
        ]
    for multicast, save_tape, consumers, cached, block, stream_input in variants:
        run, refresh = placed_decoder.make(x, w1, b1, w2, b2, multicast=multicast, save_tape=save_tape,
                                           consumers=consumers, cache_weights=cached, block=block,
                                           stream_input=stream_input, batched_k=mode in ("block", "prefetch"), prefetch=mode == "prefetch")
        actual, tape, us = timed(run)
        difference = actual - reference
        result = {"mode": "routed", "multicast": multicast, "save_tape": save_tape, "consumer_columns": consumers,
                  "cache_weights": cached, "block": block, "stream_input": stream_input, "usec": us, "exact": torch.equal(actual, reference), "max_abs": difference.abs().max().item(),
                  "relative_l2": (difference.norm() / reference.norm()).item()}
        if tape is not None:
            result.update(tape_exact=torch.equal(tape, reference_tape),
                          tape_relative_l2=((tape - reference_tape).norm() / reference_tape.norm()).item())
        if refresh is not None and mode != "profile":
            _, _, load_us = timed(lambda: (refresh() or x, None))
            result["refresh_weights_us"] = load_us
        print(json.dumps(result), flush=True)
        assert torch.isfinite(actual).all() and result["relative_l2"] < 0.01


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="check", choices=("check", "sweep", "profile", "block", "counters", "prefetch", "replay"))
    args = parser.parse_args()
    context = d.context()
    context.open_device(mesh_shape=[1, 1], device_ids=[0])
    try:
        benchmark(context.get_device(), args.mode)
    finally:
        context.close_device()


if __name__ == "__main__":
    main()
