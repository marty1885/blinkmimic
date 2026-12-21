"""Benchmark forward kinematics and compare outputs and gradients on motion frames."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from blinkmimic import rotations
from blinkmimic.kinematics import Kinematics
from blinkmimic.motion import MotionLib
from blinkmimic.robot import get_robot


def test(kin, state, weights, repeats):
    measures = []
    for i in range(repeats + 1):
        x = [t.detach().requires_grad_() for t in state]
        start = perf_counter()
        output = kin.forward(*x)
        grads = torch.autograd.grad(sum((y * w).mean() for y, w in zip(output, weights, strict=True)), x)
        if i:
            measures.append((perf_counter() - start) * 1000)
    return [v.detach() for v in output], grads, median(measures)


def max_rel(values, ref):
    return max(float((a - b).norm() / b.norm().clamp_min(1e-8)) for a, b in zip(values, ref, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=5)
    opts = parser.parse_args()
    torch.manual_seed(77)
    robot = get_robot("g1")
    old = Kinematics(robot, "cpu")
    new = Kinematics(robot, "cpu", batch_tree=True)
    motion = MotionLib.from_dir(robot.motion_dir, robot, old, "cpu")
    state = motion.ref_state(torch.randint(motion.num_frames, (opts.rows,)))
    weights = [torch.randn_like(t) for t in old.forward(*state)]
    rotations.ELEMENTWISE = True
    ref, grad_ref, _ = test(old, state, weights, 1)
    for fk_name, fk in (("per_body", old), ("by_depth", new)):
        for elementwise in (True, False):
            rotations.ELEMENTWISE = elementwise
            vals, grads, ms = test(fk, state, weights, opts.repeats)
            output_error = max_rel(vals, ref)
            gradient_error = max_rel(grads, grad_ref)
            pos_error = max_rel((fk.positions(*state),), (ref[0],))
            print(json.dumps({"rows": opts.rows, "fk": fk_name, "elementwise": elementwise, "ms": ms,
                              "output_error": output_error, "gradient_error": gradient_error, "positions_error": pos_error}), flush=True)
            assert max(output_error, gradient_error, pos_error) < 1e-4


if __name__ == "__main__":
    main()
