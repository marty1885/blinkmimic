"""Correctness checks using G1 MuJoCo transitions and an existing BlinkMimic checkpoint."""

import argparse
import os
from unittest.mock import patch

import numpy as np
import torch
import ttml
import ttnn

from blinkmimic import resident_ops as d, resident_product as product
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, unflatten_state
from blinkmimic.motion import GOAL_Q_OFFSET, MotionLib
from blinkmimic.networks import Policy as TorchPolicy, WorldModel, policy_kwargs
from blinkmimic.resident_model import Critic, Policy, World, no_grad, unpack_state, upload
from blinkmimic.resident_data import ReferenceBank, indices
from blinkmimic.resident_state_tape import StateTape
from blinkmimic.resident_task import Task
from blinkmimic.resident_rotation import rodrigues
from blinkmimic.rotations import so3_exp
from blinkmimic.resident_update import Transition, actor_critic_update, adam, combine_params, join_rows
from blinkmimic.robot import get_robot


def state_data(state):
    return torch.cat((state[0], state[1].flatten(-2), *state[2:]), dim=-1)


def download(tensor):
    return torch.from_numpy(tensor.to_numpy(ttnn.float32).reshape(-1, tensor.shape()[-1]).copy())


def numpy_state(state):
    return {name: val.detach().numpy() for name, val in state.items()}


def check_fused_products():
    generator = torch.Generator().manual_seed(778)
    for groups, rows, columns in ((1, 32, 1), (14, 256, 3)):
        a_cpu = torch.randn(1, groups, rows, 3, 3, generator=generator, requires_grad=True)
        b_cpu = torch.randn(1, groups, rows, 3, columns, generator=generator, requires_grad=True)
        expected = a_cpu @ b_cpu
        seed = torch.randn(expected.shape, generator=generator)
        expected.backward(seed)

        def load(x):
            value = ttml.autograd.Tensor.from_numpy(x.detach().contiguous().numpy(), new_type=ttnn.float32)
            value.set_requires_grad(x.requires_grad)
            return value

        a = tuple(load(a_cpu[..., i, j:j + 1]) for i in range(3) for j in range(3))
        if columns == 1:
            b = (load(b_cpu.squeeze(-1)),)
            result = product.matvec(a, b[0])
        else:
            b = tuple(load(b_cpu[..., i, j:j + 1]) for i in range(3) for j in range(columns))
            result = d.cat(*product.product(a, b, 3, 3, columns))
        assert d.raw(result).memory_config() == ttnn.DRAM_MEMORY_CONFIG
        torch.testing.assert_close(torch.from_numpy(result.to_numpy(ttnn.float32)),
                                   expected.detach().flatten(-2), atol=2e-6, rtol=2e-6)
        result.set_grad(d.raw(load(seed.flatten(-2))))
        result.backward()
        for parts, gradient in ((a, a_cpu.grad.flatten(-2)), (b, b_cpu.grad.flatten(-2))):
            actual = torch.cat([ttnn.to_torch(t.get_grad()) for t in parts], dim=-1)
            torch.testing.assert_close(actual, gradient, atol=2e-6, rtol=2e-6)
        d.context().reset_graph()
    print("fused FP32 geometry forward and backward parity passed", flush=True)



def check_packed_reward(task, bank, frames, ends, state, action, previous):
    copies = 1024 // frames.numel()
    packed = state_data(state).repeat(copies, 1)
    ref = bank((indices(frames.repeat(copies)), indices(ends.repeat(copies))), 0)
    action, previous = upload(action.repeat(copies, 1)), upload(previous.repeat(copies, 1))
    results = []
    for compact in (False, True):
        input_state = upload(packed, trainable=True)
        current = unpack_state(input_state, task.default_q.shape()[3])
        if compact:
            position_error, reward = task.body_reward(current, ref, action, previous)
        else:
            features = task.body_features(current, ref)
            position_error = features[0]
            reward = task.rewards(current, ref, action, previous, features)
        d.mean(reward).backward()
        results.append((download(position_error), download(reward), ttnn.to_torch(input_state.get_grad())))
        d.context().reset_graph()
    for a, b in zip(*results, strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-3)
    print("packed FK, rewards, and state gradients match the original layout", flush=True)




def check_recurrent_state_tape(world, state, action, xi):
    if os.environ.get("BLINKMIMIC_SCALAR_STATE_TAPE") != "1":
        return

    for batch in (1280, 2048):
        repeats = batch // state.shape[0]
        horizon = 8
        action_dev = upload(action.repeat(repeats, 1))
        xi_dev = upload(xi.repeat(repeats, 1))
        seed = torch.Generator().manual_seed(139)
        weights = upload(torch.randn(horizon * batch, state.shape[1], generator=seed))
        results = []
        for direct in ("0", "1"):
            with patch.dict(os.environ, {"BLINKMIMIC_DIRECT_STATE_TAPE": direct}):
                raw_state = upload(state.repeat(repeats, 1), trainable=True)
                current = unpack_state(raw_state, world.joints)
                tape = StateTape.allocate(current, horizon, world.structured)
                assert (tape is not None) == (direct == "1")
                prepared = world.prepare()
                states = []
                for step in range(horizon):
                    outputs = tape.views(step) if tape is not None else None
                    current = world.step(current, action_dev, xi_dev, prepared, tape_destinations=outputs)
                    states.append(current)
                merged = tape.join(states) if tape is not None else join_rows(states)
                packed = d.cat(merged[0], *merged[1], *merged[2:])
                loss = d.mean(d.mul(packed, weights))
                loss.backward()
                results.append((download(packed), ttnn.to_torch(raw_state.get_grad())))
                d.context().reset_graph()
        for old, new in zip(*results, strict=True):
            torch.testing.assert_close(new, old, atol=2e-7, rtol=2e-5)
        print(f"direct scalar state tape and initial-state adjoint match at batch {batch}", flush=True)


def check_rodrigues():
    gen = torch.Generator().manual_seed(14)
    base = torch.randn((256, 3), generator=gen)
    for scale in (0.0, 0.001, 0.3, 2.0):
        vectors = (base.double() * scale).requires_grad_()
        expected = so3_exp(vectors)
        seed = torch.randn(expected.shape, generator=gen)
        expected.backward(seed)
        value = upload(vectors.detach(), trainable=True)
        result = d.cat(*rodrigues(value))
        torch.testing.assert_close(download(result), expected.detach().float().flatten(-2), atol=3e-6, rtol=2e-5)
        result.set_grad(d.raw(upload(seed.flatten(-2))))
        result.backward()
        actual = ttnn.to_torch(value.get_grad()).reshape(-1, 3)
        torch.testing.assert_close(actual, vectors.grad.float(), atol=2e-5, rtol=2e-4, msg=f"Rodrigues gradient at scale {scale}")
        d.context().reset_graph()
    print("analytical Rodrigues forward and backward parity passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="logs/bh-real/full-40/last.pt")
    parser.add_argument("--motion-dir", default="data/lafan1_full")
    args = parser.parse_args()
    torch.manual_seed(0)
    robot = get_robot("g1")
    kin = Kinematics(robot, "cpu")
    motion = MotionLib.from_dir(args.motion_dir, robot, kin, "cpu")
    xi_layout = XiLayout(robot, "cpu")
    nominal = torch.tensor(robot.default_joint_pos_list())
    mdp = MDP(kin, motion, nominal, xi_layout.dim, robot.sensing)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    mdp.feet = [robot.tracked_bodies.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    if cfg["ref_contact_fix"]:
        motion.set_ref_contact(mdp.feet)
    batch = 32
    sim = TrackingSim(make_sim(robot, "cpu"), batch, robot, motion, mdp, "cpu", eval_mode=True)
    sim.reset(torch.arange(batch), motion.clip_start[:batch] + 20)
    goal = motion.goal(sim.f, cfg["goal_frames"])
    obs = sim.observe()
    hist = obs.unsqueeze(1).expand(-1, cfg["hist"], -1)
    action = (motion.q[sim.f + 1] - nominal) / sim.alpha
    record = sim.step(action)
    state, target = (unflatten_state(record[key]) for key in ("s", "s1"))
    xi = xi_layout.normalize(record["xi"])
    joints = robot.num_joints

    widths = lambda key: tuple(map(int, cfg[key].split(",")))
    wm_ref = WorldModel(joints, xi_layout.dim, structured=cfg["wm_structured"], hidden=widths("wm_hidden"))
    wm_ref.load_state_dict(ck["wm"])
    pi_ref = TorchPolicy(mdp.obs_dim, goal.shape[-1], joints, hist=cfg["hist"],
                         enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
                         **policy_kwargs(cfg, robot))
    pi_ref.load_state_dict(ck["pi"])
    with torch.no_grad():
        expected_action = pi_ref(hist, goal)
        expected_next = state_data(wm_ref.step(state, action, record["a_prev"], xi))

    ctx = d.context()
    ctx.open_device(mesh_shape=[1, 1], device_ids=[0])
    try:
        check_fused_products()
        check_rodrigues()
        world = World(numpy_state(ck["wm"]), joints, cfg["wm_structured"])
        policy = Policy(numpy_state(ck["pi"]), GOAL_Q_OFFSET if cfg["pi_ref_skip"] else None, cfg["hist"])
        state_dev = unpack_state(upload(state_data(state)), joints)
        target_dev = upload(state_data(target))
        action_dev, xi_dev = upload(action), upload(xi)
        goal_dev = upload(goal)
        history = tuple(upload(obs) for _ in range(cfg["hist"]))
        with no_grad():
            a = policy(history, goal_dev)
            pred = world.step(state_dev, action_dev, xi_dev)
            packed = d.cat(pred[0], *pred[1], *pred[2:])
            actual_action = download(a)
            print("policy action RMS", (actual_action - expected_action).square().mean().sqrt().item())
            torch.testing.assert_close(actual_action, expected_action, atol=0.035, rtol=0.03)
            difference = download(packed) - expected_next
            print("world next-state per-block RMS", [round(block.square().mean().sqrt().item(), 6)
                                                    for block in difference.split((3, 9, 3, 3, joints, joints), -1)])
            assert difference.abs().max() < 0.15
            assert difference.square().mean().sqrt() < 0.025
        print("checkpoint policy and world-model forward parity passed", flush=True)
        check_recurrent_state_tape(world, state_data(state), action, xi)

        optim = ttml.optimizers.AdamW(world.net.parameters,
                                     ttml.optimizers.AdamWConfig.make(5e-5, 0.9, 0.999, 1e-8, 0.0))
        metrics = []
        for _ in range(6):
            optim.zero_grad()
            pred = world.step(state_dev, action_dev, xi_dev)
            packed = d.cat(pred[0], *pred[1], *pred[2:])
            loss = d.mean(d.square(d.sub(packed, target_dev)))
            loss.backward()
            assert all(p.is_grad_initialized() for p in world.net.parameters.values())
            metrics.append(loss)
            optim.step()
            ctx.reset_graph()
        values = [float(download(loss).item()) for loss in metrics]
        print("resident world-model losses", values, flush=True)
        assert all(np.isfinite(values)) and values[-1] < values[0]

        frames = record["f"]
        frame = (indices(frames), indices(motion.clip_end[motion.clip_id[frames]]))
        bank = ReferenceBank(motion, cfg["goal_frames"], mdp.feet)
        task = Task(mdp, kin, cfg["contact_reward"])
        raw_xi, previous = upload(record["xi"]), upload(record["a_prev"])
        with no_grad():
            ref = bank(frame, 0)
            torch.testing.assert_close(download(ref.goal), goal)
            features = task.body_features(state_dev, ref)
            torch.testing.assert_close(download(task.position_errors(state_dev, ref)), download(features[0]))
            reward = task.rewards(state_dev, ref, action_dev, previous, features)
            expected = mdp.reward(state, frames, action, record["a_prev"], w_contact=cfg["contact_reward"])
            torch.testing.assert_close(download(reward).flatten(), expected, atol=5e-5, rtol=1e-3)
            torch.testing.assert_close(download(task.obs(state_dev, previous, raw_xi, ref.r, noise=False)),
                                       mdp.obs(state, record["a_prev"], record["xi"], frames), atol=2e-5, rtol=2e-5)
            survival = task.survival(state_dev, ref)
            torch.testing.assert_close(download(survival).flatten(), 1 - mdp.soft_termination(state, frames),
                                       atol=2e-5, rtol=2e-5)
        print("resident observations, motion lookup, FK reward and survival parity passed", flush=True)
        check_packed_reward(task, bank, frames, motion.clip_end[motion.clip_id[frames]], state, action, record["a_prev"])
        critic = Critic(numpy_state(ck["critic"]))
        params = combine_params(policy.encoder, policy.decoder)
        pi_opt = adam(params, 1e-5, cfg["pi_beta1"], 0.95)
        v_opt = adam(critic.net.parameters, 2e-5)
        transition = Transition(upload(state_data(state)), target_dev, action_dev, previous, raw_xi,
                                xi_dev, upload((~record["done"]).float().reshape(-1, 1)), frame, history)
        watched = [params["dec.8.bias"], critic.net.parameters["net.4.bias"]]
        before = [download(p) for p in watched]
        actor_loss, critic_loss = actor_critic_update(
            world, policy, critic, task, transition, bank, params, pi_opt, v_opt, 2, cfg["gamma"],
            cfg["lam"], 2, cfg["pi_clip_value"], noise=False, update_critic_norm=False)
        losses = [float(download(loss).item()) for loss in (actor_loss, critic_loss)]
        print("resident actor and critic losses", losses, flush=True)
        assert all(np.isfinite(losses))
        assert all(p.is_grad_initialized() for p in params.values())
        assert all(p.is_grad_initialized() for p in critic.net.parameters.values())
        for p, original in zip(watched, before, strict=True):
            updated = download(p)
            assert torch.isfinite(updated).all() and not torch.equal(original, updated)
    finally:
        ctx.reset_graph()
        ctx.close_device()


if __name__ == "__main__":
    main()
