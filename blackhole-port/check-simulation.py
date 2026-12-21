"""Check native reset, kinematics, and deterministic multithreaded physics on G1."""

import json
import os

import numpy as np
import torch

from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import MotionLib
from blinkmimic.robot import get_robot


def main():
    dev = "cpu"
    robot = get_robot("g1")
    kin = Kinematics(robot, dev)
    motion = MotionLib.from_dir(robot.motion_dir, robot, kin, dev)
    nominal = torch.tensor(robot.default_joint_pos_list())
    mdp = MDP(kin, motion, nominal, XiLayout(robot, dev).dim, robot.sensing)
    n = 4
    frames = torch.arange(n) * 40 + 10
    ids = torch.arange(n)
    os.environ["BLINKMIMIC_SIM_THREADS"] = "1"
    serial = TrackingSim(make_sim(robot, dev), n, robot, motion, mdp, dev, eval_mode=True)
    os.environ["BLINKMIMIC_SIM_THREADS"] = "4"
    threaded = TrackingSim(make_sim(robot, dev), n, robot, motion, mdp, dev, eval_mode=True)
    serial.reset(ids, frames)
    threaded.reset(ids, frames)
    expected = list(motion.ref_state(frames))
    expected[4] = expected[4].clamp(kin.q_lo, kin.q_hi)
    reset_error = max((actual - target).abs().max().item()
                      for actual, target in zip(serial.state(), expected, strict=True))
    threaded_error = 0.0
    for _ in range(100):
        action = (motion.q[serial.f + 1] - nominal) / serial.alpha
        a, b = serial.step(action), threaded.step(action)
        threaded_error = max(threaded_error, (a["s1"] - b["s1"]).abs().max().item())
        torch.testing.assert_close(a["r"], b["r"], rtol=0, atol=0)
    serial.refresh()
    native_p = torch.tensor(np.stack([
        [data.xpos[model.body(body).id].copy() for body in robot.tracked_bodies]
        for model, data in zip(serial.native.models, serial.native.data, strict=True)
    ]), dtype=torch.float32)
    predicted_p = kin.forward(*serial.state())[0]
    fk_max_m = (native_p - predicted_p).abs().max().item()
    print(json.dumps({"reset_error": reset_error, "threaded_step_error": threaded_error, "fk_max_m": fk_max_m}))
    assert reset_error < 1e-5 and threaded_error == 0 and fk_max_m < 1e-5


if __name__ == "__main__":
    main()
