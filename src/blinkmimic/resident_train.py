"""Online BlinkMimic training with native TTML updates and a MuJoCo boundary."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import ttnn

from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

from . import resident_ops as d
from .dr import XiLayout
from .env import TrackingSim, make_sim
from .kinematics import Kinematics
from .mdp import MDP, unflatten_state
from .motion import GOAL_Q_OFFSET, MotionLib
from .resident_data import ReferenceBank, indices
from .resident_model import Critic, Policy, World, no_grad, upload, unpack_state
from .resident_task import Task
from .resident_trace import DeviceRng, ReplaySlot, StaticCollector, StageTrace, Trace, assign, row_storage, tile_storage
from .resident_update import Transition, actor_critic_update, adam, combine_params, fit_critic, model_optimizer, world_update
from .robot import get_robot


class PhaseTimes:
    def __init__(self, enabled):
        self.enabled = enabled
        self.values = defaultdict(float)

    @contextmanager
    def measure(self, name, sync=True):
        if not self.enabled:
            yield
            return
        start = perf_counter()
        yield
        if sync:
            ttnn.synchronize_device(d.context().get_device())
        self.values[name] += perf_counter() - start

    def report(self):
        if self.enabled:
            seconds = dict(self.values)
            print(json.dumps({"phase_seconds": seconds, "measured_seconds": sum(seconds.values())}), flush=True)
            self.values.clear()


def to_numpy_state(state):
    return {name: value.detach().numpy() for name, value in state.items()}


def upload_state(flat):
    p, r, v, w, q, qd = unflatten_state(flat)
    return upload(torch.cat((p, r.flatten(-2), v, w, q, qd), dim=-1))


class Collector:
    def __init__(self, env, bank, policy, layout, size):
        self.env, self.bank, self.policy = env, bank, policy
        self.center, self.scale = upload(layout.center), upload(layout.scale)
        self.history = None
        self.replay = deque(maxlen=size)

    def collect(self, action_noise, timer):
        env, policy = self.env, self.policy
        with timer.measure("policy_collection"):
            frames = env.f
            ends = env.motion.clip_end[env.motion.clip_id[frames]]
            frame_ids = indices(frames), indices(ends)
            obs = upload(env.observe())
            fresh = ttnn.gt(d.raw(upload((env.ep_step == 0).float().reshape(-1, 1))), 0)
            with no_grad():
                if self.history is None:
                    self.history = (obs,) * policy.hist
                else:
                    self.history = (*[d.select(fresh, obs, x) for x in self.history[1:]], obs)
                goal = self.bank.goal(frame_ids)
                policy.obs_norm.update(obs)
                policy.goal_norm.update(goal)
                action = d.raw(policy(self.history, goal))
                noise = ttnn.randn(action.shape, dtype=ttnn.float32, device=d.context().get_device())
                action = ttnn.clip(ttnn.add(action, ttnn.multiply(noise, action_noise)), -20.0, 20.0)
            # Action readback and observed transitions are the MuJoCo boundary.
            applied = torch.from_numpy(d.leaf(action).to_numpy(ttnn.float32).reshape(env.N, env.J).copy())
        with timer.measure("mujoco_environment", sync=False):
            tr = env.step(applied)
        with timer.measure("replay_ingress"):
            xi = upload(tr["xi"])
            entry = Transition(
                upload_state(tr["s"]), upload_state(tr["s1"]), d.leaf(action), upload(tr["a_prev"]),
                xi, d.div(d.sub(xi, self.center), self.scale), upload((~tr["cut"]).float().reshape(-1, 1)),
                frame_ids, self.history,
            )
        self.replay.append(entry)
        return entry


def metrics_value(tensor):
    return float(tensor.to_numpy(ttnn.float32).item())


def save_policy(path, checkpoint, policy, rows):
    source = checkpoint.get("pi_live", checkpoint["pi"])
    state = source.copy()
    for net in (policy.encoder, policy.decoder):
        for key, tensor in net.parameters.items():
            state[key] = torch.from_numpy(tensor.to_numpy(ttnn.float32).copy()).reshape_as(source[key])
    for prefix, norm in (("obs_norm", policy.obs_norm), ("goal_norm", policy.goal_norm)):
        for name in ("mean", "var", "count"):
            key = f"{prefix}.{name}"
            values = getattr(norm, name).to_numpy(ttnn.float32)
            state[key] = torch.from_numpy(values.copy()).reshape_as(source[key]).to(source[key].dtype)
    payload = {"pi": state, "args": checkpoint["args"],
               "iteration": checkpoint.get("iteration", 0) + len(rows),
               "wall_time": checkpoint.get("wall_time", 0.0) + sum(row.get("update_wall_seconds", 0.0) for row in rows),
               "resident_updates": len(rows), "resident_real_transitions": rows[-1]["real_transitions"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    print(json.dumps({"policy_checkpoint": str(path), "resident_updates": len(rows)}), flush=True)


def run(args, ck, robot, kin, motion, layout, mdp, env):
    cfg = ck["args"]
    world = World(to_numpy_state(ck["wm"]), robot.num_joints, cfg["wm_structured"])
    policy = Policy(to_numpy_state(ck.get("pi_live", ck["pi"])),
                    GOAL_Q_OFFSET if cfg["pi_ref_skip"] else None, cfg["hist"])
    critic = Critic(to_numpy_state(ck["critic"]))
    bank = ReferenceBank(motion, cfg["goal_frames"], mdp.feet)
    task = Task(mdp, kin, cfg["contact_reward"])
    pi_params = combine_params(policy.encoder, policy.decoder)
    static = args.trace or args.static_eager
    wm_opt = model_optimizer(args.optimizer or cfg["wm_opt"], world.net.parameters, (world.net,), args.lr,
                             traced=static)
    pi_opt = model_optimizer(args.optimizer or cfg["pi_opt"], pi_params, (policy.encoder, policy.decoder),
                             args.lr, cfg["pi_beta1"], 0.95, traced=static)
    critic_opt = adam(critic.net.parameters, args.lr, traced=static)
    error_floor = upload(np.repeat([0.003, 0.005, 0.02, 0.05, 0.003, 0.05],
                                   [3, 3, 3, 3, robot.num_joints, robot.num_joints]))
    rng = random.Random(args.seed)
    logs = []
    timer = PhaseTimes(args.profile_phases)

    def actor(start, noise_rng=None, mark=None, stage_critic=None):
        return actor_critic_update(
            world, policy, critic, task, start, bank, pi_params, pi_opt, critic_opt,
            args.horizon, cfg["gamma"], cfg["lam"], args.critic_epochs, cfg["pi_clip_value"],
            noise_rng=noise_rng, mark=mark, critic_minibatches=args.critic_minibatches,
            normalize_critic_once=args.normalize_critic_once, packed_history=args.packed_history, stage_critic=stage_critic)

    if static:
        def train_critic(x, target):
            forward = critic.net if args.normalize_critic_once else critic
            return fit_critic(critic, forward, critic_opt, x, target, args.critic_epochs, args.critic_minibatches)

        critic_width = critic.net.blocks[0][0].shape()[3]
        def checkpoint_policy(update, rows):
            stem = args.save_policy.stem
            path = args.save_policy.with_name(f"{stem}-{update:06d}{args.save_policy.suffix}")
            save_policy(path, ck, policy, rows)

        rows = traced_run(args, cfg, env, layout, mdp, bank, world, policy, wm_opt, error_floor, actor, rng, timer,
                          train_critic, critic_width, checkpoint_policy=checkpoint_policy)
        for row in rows:
            print(json.dumps(row), flush=True)
        validate_metrics(rows)
        if args.save_policy is not None:
            save_policy(args.save_policy, ck, policy, rows)
        return

    collector = Collector(env, bank, policy, layout, args.replay_steps)
    print(f"TTML device {args.device} ready. Collecting with {env.N} G1 environments.", flush=True)
    for i in range(args.warmup_steps + int(args.updates * args.collect_steps)):
        tr = collector.collect(cfg["action_noise"], timer)
        with timer.measure("world_normalizers"), no_grad():
            state = unpack_state(tr.state, world.joints)
            target = unpack_state(tr.next_state, world.joints)
            world.update_norms(state, target, tr.action, tr.xi_norm)
        if i + 1 == args.warmup_steps:
            timer.values.clear()
        if i + 1 != args.warmup_steps + int((len(logs) + 1) * args.collect_steps):
            continue
        print(f"Update {len(logs) + 1} of {args.updates} fitting the world model", flush=True)
        replay = list(collector.replay)
        with timer.measure("world_update"):
            for _ in range(args.world_batches):
                offset = rng.randrange(len(replay) - args.window + 1)
                wm_loss = world_update(world, wm_opt, replay[offset:offset + args.window], error_floor)
        print(f"Update {len(logs) + 1} of {args.updates} updating the actor and critic", flush=True)
        start = rng.choice(replay)
        with timer.measure("actor_critic"):
            actor_loss, critic_loss = actor(start)
        timer.report()
        logs.append((i + 1, wm_loss, actor_loss, critic_loss))
    # Metrics are read after the training smoke, outside the update loop.
    rows = [metric_row(step, env.N, wm, pi, v) for step, wm, pi, v in logs]
    for row in rows:
        print(json.dumps(row), flush=True)
    validate_metrics(rows)
    if args.save_policy is not None:
        save_policy(args.save_policy, ck, policy, rows)


def metric_row(step, batch, wm, pi, v):
    return {"sim_steps": step, "real_transitions": step * batch, "world_loss": metrics_value(wm),
            "actor_loss": metrics_value(pi), "critic_loss": metrics_value(v)}


def validate_metrics(rows):
    if any(not np.isfinite(row[key]) for row in rows for key in ("world_loss", "actor_loss", "critic_loss")):
        raise RuntimeError("Non-finite resident training metrics")


def traced_run(args, cfg, env, layout, mdp, bank, world, policy, wm_opt, error_floor, actor, rng, timer,
               train_critic, critic_width, checkpoint_policy=None):
    collector = StaticCollector(env, bank, policy, world, layout, args.replay_steps, mdp.obs_dim, args.seed,
                                io_queue=int(args.two_cq))
    widths = (collector.data_width, collector.history_width)
    wm_rows = args.world_batch or env.N
    actor_rows = args.policy_batch or env.N
    world_widths = (collector.data_width, None) if os.environ.get("BLINKMIMIC_WORLD_DATA_ONLY") == "1" else widths
    world_batch = [ReplaySlot.allocate(wm_rows, *world_widths, collector.history_dtype) for _ in range(args.window)]
    actor_batch = ReplaySlot.allocate(actor_rows, *widths, collector.history_dtype)
    row_rng = random.Random(args.seed + 2)

    def row_offset(rows):
        return 32 * row_rng.randrange((env.N - rows) // 32 + 1) if rows < env.N else 0
    wm = d.leaf(tile_storage(1))
    metrics = row_storage(3)
    noise_rng = DeviceRng(actor_rows * args.horizon, mdp.obs_dim, args.seed + 1)
    def transition(slot):
        return slot.transition(env.J, layout.dim, mdp.obs_dim, policy.hist)

    def world_body():
        assign(wm, world_update(world, wm_opt, [transition(slot) for slot in world_batch], error_floor))

    stage_critic = None
    if args.overlap_critic:
        n = actor_rows * args.horizon
        cache_bf16 = args.normalize_critic_once and os.environ.get("BLINKMIMIC_ACTOR_CACHE_CRITIC_BF16") == "1"
        critic_x = d.leaf(tile_storage(critic_width, n, ttnn.bfloat16 if cache_bf16 else ttnn.float32))
        critic_target = d.leaf(tile_storage(1, n))
        actor_metric = d.leaf(tile_storage(1))

        def stage_critic(x, target):
            assign(critic_x, x)
            assign(critic_target, target)

        def critic_body():
            critic_loss = train_critic(critic_x, critic_target)
            ttnn.copy(ttnn.untilize(d.raw(d.cat(wm, actor_metric, critic_loss))), metrics)

    def actor_body():
        mark = ac_trace.mark if args.profile_actor_stages else None
        actor_loss, critic_loss = actor(transition(actor_batch), noise_rng, mark, stage_critic)
        if stage_critic is None:
            ttnn.copy(ttnn.untilize(d.raw(d.cat(wm, actor_loss, critic_loss))), metrics)
        else:
            assign(actor_metric, actor_loss)

    wm_trace = Trace(world_body)
    ac_trace = StageTrace(actor_body) if args.profile_actor_stages else Trace(actor_body)
    critic_trace = Trace(critic_body) if stage_critic is not None else None
    traces = (collector.policy_trace, collector.ingress_trace, wm_trace, ac_trace)
    rows = []
    completed = 0
    pending = None

    def record_metrics(step, elapsed):
        wm_loss, actor_loss, critic_loss = ttnn.to_torch(metrics).reshape(-1).tolist()
        rows.append({"sim_steps": step, "real_transitions": step * env.N, "world_loss": wm_loss,
                     "actor_loss": actor_loss, "critic_loss": critic_loss,
                     "update_wall_seconds": elapsed if elapsed is not None else perf_counter() - step_started})
        if args.save_policy_every:
            validate_metrics(rows[-1:])
            if len(rows) % 50 == 0:
                print(json.dumps({"update": len(rows), **rows[-1]}), flush=True)
    mode = "traced" if args.trace else "static eager"
    print(f"TTML device {args.device} ready with {env.N} G1 environments in {mode} mode.", flush=True)
    step_started = perf_counter()
    pool = ThreadPoolExecutor(max_workers=1) if args.overlap_collection else None
    try:
        for i in range(args.warmup_steps + int(args.updates * args.collect_steps)):
            update_step = args.warmup_steps + int((completed + 1) * args.collect_steps)
            last_update_step = args.warmup_steps + int(completed * args.collect_steps)
            split_world = args.split_world_overlap and update_step - last_update_step >= 3
            update_due = i + 1 == update_step
            first_world_due = split_world and i + 3 == update_step
            world_overlap_due = args.overlap_world and i + 2 == update_step
            future = None
            if pool is not None and (update_due or world_overlap_due or first_world_due or pending is not None):
                action = collector.prepare_action(cfg["action_noise"], timer)
                future = pool.submit(collector.step_environment, action, timer)
            else:
                collector.collect(cfg["action_noise"], timer)
            if i + 1 == args.warmup_steps:
                timer.values.clear()
                step_started = perf_counter()
            finished_critic = pending
            if pending is not None:
                # The policy collection and simulator do not read the critic. Run
                # this tail before the next world update can overwrite its metric.
                with timer.measure("critic_enqueue", sync=False):
                    if args.trace and not critic_trace.armed:
                        # This eager warmup runs after other traces are active.
                        # Only the preallocated optimizer state survives it.
                        with corruptible_allocation_scope(critic_trace.device):
                            critic_trace()
                    else:
                        critic_trace()
                critic_trace.armed = args.trace
                pending = None
            if first_world_due or world_overlap_due or (update_due and not args.overlap_world):
                replay = collector.entries
                n_batches = 1 if first_world_due else args.world_batches - int(split_world)
                print(f"Update {completed + 1} of {args.updates} fitting the world model", flush=True)
                with timer.measure("world_update"):
                    for _ in range(n_batches):
                        offset = rng.randrange(len(replay) - args.window + 1)
                        row = row_offset(wm_rows)
                        for target, source in zip(world_batch, replay[offset:offset + args.window], strict=True):
                            target.copy_rows_from(source, row, preallocated=args.preallocated_replay_copy)
                        wm_trace()
            if update_due:
                print(f"Update {completed + 1} of {args.updates} updating the actor and critic", flush=True)
                with timer.measure("actor_critic"):
                    actor_batch.copy_rows_from(rng.choice(collector.entries), row_offset(actor_rows),
                                               preallocated=args.preallocated_replay_copy)
                    ac_trace()
            if future is not None:
                collector.record_transition(action, future.result(), timer)
            if finished_critic is not None:
                # A blocking read here lets the simulator thread enter MuJoCo
                # before the host waits on the device queue.
                record_metrics(*finished_critic)
            if not update_due:
                continue
            if critic_trace is None:
                record_metrics(i + 1, None)
            else:
                ttnn.synchronize_device(d.context().get_device())
                pending = (i + 1, perf_counter() - step_started)
            timer.report()
            step_started = perf_counter()
            completed += 1
            if args.save_policy_every and completed % args.save_policy_every == 0:
                # With the critic overlapped, its metric arrives in the following collection step.
                snapshot = rows if pending is None else [
                    *rows, {"real_transitions": (i + 1) * env.N, "update_wall_seconds": pending[1]},
                ]
                checkpoint_policy(completed, snapshot)
                step_started = perf_counter()
            if args.trace and completed == 1:
                for trace in traces:
                    trace.armed = True
        if pending is not None:
            critic_trace()
            record_metrics(pending[0], None)
            rows[-1]["update_wall_seconds"] += pending[1]
        if critic_trace is not None:
            print(json.dumps({"critic_trace_replays": critic_trace.replays}))
        print(json.dumps({"trace_replays": {name: trace.replays for name, trace in
                                            zip(("policy", "ingress", "world", "actor_critic"), traces, strict=True)}}))
        return rows
    finally:
        if pool is not None:
            pool.shutdown()
        if critic_trace is not None:
            critic_trace.close()
        ac_trace.close()
        wm_trace.close()
        collector.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--collect-steps", type=Fraction, default=Fraction(2),
                        help="average simulator steps per update, e.g. 2.5 alternates two and three")
    parser.add_argument("--replay-steps", type=int, default=128)
    parser.add_argument("--world-batches", type=int, default=1)
    parser.add_argument("--critic-epochs", type=int, default=2)
    parser.add_argument("--world-batch", type=int, help="replay windows per world-model update")
    parser.add_argument("--policy-batch", type=int, help="imagination starts per actor update")
    parser.add_argument("--critic-minibatches", type=int, default=1,
                        help="contiguous critic minibatches per epoch")
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--static-eager", action="store_true",
                        help="use the same static buffers and optimizer as tracing, with eager dispatch")
    parser.add_argument("--two-cq", action="store_true", help="Upload simulator replay on a separate hardware queue")
    parser.add_argument("--overlap-collection", action="store_true",
                        help="simulate the last collection step during learning from completed replay")
    parser.add_argument("--profile-phases", action="store_true")
    parser.add_argument("--overlap-critic", action="store_true", help="Fit the critic during the next simulator step")
    parser.add_argument("--overlap-world", action="store_true",
                        help="fit the world model during the preceding simulator step")
    parser.add_argument("--split-world-overlap", action="store_true",
                        help="fit the first world batch during the extra simulator step on three-step updates")
    parser.add_argument("--normalize-critic-once", action="store_true")
    parser.add_argument("--packed-history", action="store_true")
    parser.add_argument("--preallocated-replay-copy", action="store_true")
    parser.add_argument("--save-policy", type=Path)
    parser.add_argument("--save-policy-every", type=int, default=0,
                        help="Write an intermediate policy checkpoint every N learner updates")
    parser.add_argument("--profile-actor-stages", action="store_true")
    parser.add_argument("--optimizer", choices=("adam", "muon"))
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if args.static_eager:
        args.trace = False
    if args.save_policy_every < 0 or (args.save_policy_every and
            (args.save_policy is None or not (args.trace or args.static_eager))):
        parser.error("--save-policy-every requires --save-policy and the static learner")
    if args.two_cq and not (args.trace or args.static_eager):
        parser.error("Separate simulator I/O requires static execution")
    if args.profile_actor_stages and not args.trace:
        parser.error("Actor stage profiling requires trace replay")
    if (args.trace or args.static_eager) and args.batch % 32:
        parser.error("The traced path expects a batch aligned to 32 environments")
    if min(args.batch, args.updates, args.window, args.horizon, args.collect_steps,
           args.world_batches, args.critic_epochs) < 1:
        parser.error("Batch, horizons and update counts must be positive")
    for batch in (args.world_batch, args.policy_batch):
        if batch is not None and (
            not (args.trace or args.static_eager) or batch < 32 or batch > args.batch or batch % 32
        ):
            parser.error("Separate learner batches require static execution and 32-aligned sizes within the collector batch")
    critic_rows = args.horizon * (args.policy_batch or args.batch)
    if args.critic_minibatches < 1 or critic_rows % args.critic_minibatches:
        parser.error("Critic minibatches must divide the imagined batch")
    if args.overlap_collection and not (args.trace or args.static_eager):
        parser.error("Collection overlap requires static execution")
    if args.overlap_critic and (not args.overlap_collection or args.profile_actor_stages):
        parser.error("Critic overlap requires collection overlap and the whole actor trace")
    if args.overlap_world and (not args.overlap_collection or args.collect_steps < 2):
        parser.error("World-model overlap requires collection overlap and at least two steps per update")
    if args.split_world_overlap and (not args.overlap_world or args.world_batches < 2):
        parser.error("Split overlap requires world overlap and at least two world-model batches")
    completed_steps = args.warmup_steps + int(args.collect_steps) - int(args.overlap_collection) - int(args.overlap_world)
    if args.split_world_overlap and args.collect_steps >= 3:
        completed_steps -= 1
    if args.replay_steps < args.window or completed_steps < args.window:
        parser.error("The first world-model update needs a complete replay window")

    torch.manual_seed(args.seed)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    robot = get_robot(cfg.get("robot", "g1"))
    kin = Kinematics(robot, "cpu")
    motion = MotionLib.from_dir(str(args.motion_dir), robot, kin, "cpu")
    layout = XiLayout(robot, "cpu")
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), layout.dim, robot.sensing)
    mdp.feet = [robot.tracked_bodies.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    if cfg["ref_contact_fix"]:
        motion.set_ref_contact(mdp.feet)

    env = TrackingSim(make_sim(robot, "cpu"), args.batch, robot, motion, mdp, "cpu", gamma=cfg["gamma"],
                      fail_reset=cfg["fail_reset"], bin_fix=cfg["bin_fix"])
    if env.pipe.stateful:
        raise ValueError("Resident imagination currently supports stateless G1 sensing")
    env.reset(torch.arange(args.batch))
    ctx = d.context()
    ctx.open_device(mesh_shape=[1, 1], device_ids=[args.device], num_command_queues=1 + int(args.two_cq))
    try:
        run(args, ck, robot, kin, motion, layout, mdp, env)
    finally:
        ctx.reset_graph()
        ctx.close_device()


if __name__ == "__main__":
    main()
