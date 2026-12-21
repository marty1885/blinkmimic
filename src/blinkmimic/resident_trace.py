"""Static buffers and TTNN command replay for BlinkMimic training."""

from dataclasses import dataclass
import json
import os
from time import perf_counter

import numpy as np
import torch
import ttnn

from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

from . import resident_collect_history, resident_collect_normalize, resident_ingress, resident_ops as d
from .mdp import unflatten_state
from .resident_model import no_grad, unpack_state
from .resident_update import Transition


def tile_storage(width, rows=1, dtype=ttnn.float32):
    return ttnn.empty([1, 1, rows, width], dtype=dtype,
                      layout=ttnn.TILE_LAYOUT, device=d.context().get_device())


def row_storage(width, rows=1):
    return ttnn.empty([1, 1, rows, width], dtype=ttnn.float32,
                      layout=ttnn.ROW_MAJOR_LAYOUT, device=d.context().get_device())


def index_storage(batch):
    return ttnn.empty([1, batch], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=d.context().get_device())


def put_row(host, device, queue=0):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT), device, queue)


def put_indices(host, device):
    value = ttnn.Tensor(host.tolist(), [1, host.numel()], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    ttnn.copy_host_to_device_tensor(value, device)


def assign(destination, source):
    ttnn.copy(d.raw(source), d.raw(destination))


class Trace:
    def __init__(self, body):
        self.device = d.context().get_device()
        self.body = body
        self.trace = None
        self.armed = False
        self.replays = 0

    def __call__(self):
        if not self.armed:
            self.body()
            return
        if self.trace is None:
            ttnn.synchronize_device(self.device)
            trace = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                # All persistent storage is allocated before arming. Temporary
                # capture buffers are rewritten by this trace before use.
                with corruptible_allocation_scope(self.device):
                    self.body()
            except BaseException:
                ttnn.end_trace_capture(self.device, trace, cq_id=0)
                ttnn.release_trace(self.device, trace)
                raise
            ttnn.end_trace_capture(self.device, trace, cq_id=0)
            self.trace = trace
        ttnn.execute_trace(self.device, self.trace, cq_id=0, blocking=False)
        self.replays += 1

    def close(self):
        if self.trace is not None:
            ttnn.synchronize_device(self.device)
            ttnn.release_trace(self.device, self.trace)
            self.trace = None


class StageTrace(Trace):
    """Replay one graph as timed contiguous segments for phase profiling."""

    def __init__(self, body):
        super().__init__(body)
        self.segments = []

    def mark(self, completed):
        if self.trace is not None:
            trace, self.trace = self.trace, None
            ttnn.end_trace_capture(self.device, trace, cq_id=0)
            self.segments.append((completed, trace))
            self.trace = ttnn.begin_trace_capture(self.device, cq_id=0)

    def __call__(self):
        if not self.armed:
            self.body()
            return
        if not self.segments:
            ttnn.synchronize_device(self.device)
            self.trace = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                with corruptible_allocation_scope(self.device):
                    self.body()
            finally:
                if self.trace is not None:
                    trace, self.trace = self.trace, None
                    ttnn.end_trace_capture(self.device, trace, cq_id=0)
                    self.segments.append(("metrics", trace))
        ttnn.synchronize_device(self.device)
        times = {}
        for name, trace in self.segments:
            started = perf_counter()
            ttnn.execute_trace(self.device, trace, cq_id=0, blocking=True)
            times[name] = perf_counter() - started
        self.replays += 1
        print(json.dumps({"actor_stages_seconds": times}), flush=True)

    def close(self):
        if self.segments:
            ttnn.synchronize_device(self.device)
            for _, trace in self.segments:
                ttnn.release_trace(self.device, trace)
            self.segments.clear()


class DeviceRng:
    """Xorshift32 streams per lane. The device state advances on every replay."""

    def __init__(self, rows, width, seed):
        values = np.random.default_rng(seed).integers(1, 2**31 - 1, (1, 1, rows, width), dtype=np.int32)
        # Upload the integer bit pattern directly once at initialization.
        self.state = ttnn.from_torch(torch.from_numpy(values), dtype=ttnn.int32,
                                    layout=ttnn.TILE_LAYOUT, device=d.context().get_device())

    def uniform(self):
        x = self.state
        x = ttnn.bitwise_xor(x, ttnn.bitwise_left_shift(x, 13))
        x = ttnn.bitwise_xor(x, ttnn.bitwise_and(ttnn.bitwise_right_shift(x, 17), 0x7fff))
        x = ttnn.bitwise_xor(x, ttnn.bitwise_left_shift(x, 5))
        ttnn.copy(x, self.state)
        mantissa = ttnn.typecast(ttnn.bitwise_and(x, 0x7fffff), ttnn.float32)
        return ttnn.multiply(ttnn.add(mantissa, 0.5), 2.0**-23)

    def normal(self):
        u, v = self.uniform(), self.uniform()
        radius = ttnn.sqrt(ttnn.multiply(ttnn.log(u), -2.0))
        return ttnn.multiply(radius, ttnn.cos(ttnn.multiply(v, 2 * np.pi)))


@dataclass
class ReplaySlot:
    data: object
    history: object
    frame: tuple

    @classmethod
    def allocate(cls, batch, data_width, hist_width, history_dtype=ttnn.float32):
        data = d.leaf(tile_storage(data_width, batch))
        if hist_width is None:
            return cls(data, None, ())
        return cls(data, d.leaf(tile_storage(hist_width, batch, history_dtype)),
                   (index_storage(batch), index_storage(batch)))

    def copy_from(self, other):
        assign(self.data, other.data)
        if self.history is None:
            return
        assign(self.history, other.history)
        for src, dest in zip(other.frame, self.frame, strict=True):
            ttnn.copy(src, dest)

    def copy_rows_from(self, other, offset, *, preallocated=False):
        batch = self.data.shape()[2]
        if batch == other.data.shape()[2]:
            self.copy_from(other)
            return
        def copy_slice(source, target, start, end):
            if preallocated:
                # The slice primitive reports writes to its caller-owned output
                # to the allocator tracker. No new output buffer is requested.
                with corruptible_allocation_scope(target.device()):
                    written = ttnn.slice(source, start, end, output_tensor=target)
                if written.buffer_unique_id() != target.buffer_unique_id():
                    raise RuntimeError("Replay slice did not use its preallocated destination")
            else:
                # The temporary is consumed by the copy on the same command
                # queue before the next trace can reuse this memory.
                with corruptible_allocation_scope(target.device()):
                    subset = ttnn.slice(source, start, end)
                    ttnn.copy(subset, target)
                    subset.deallocate()

        pairs = ((self.data, other.data),)
        if self.history is not None:
            pairs += ((self.history, other.history),)
        for target, source in pairs:
            copy_slice(d.raw(source), d.raw(target), [0, 0, offset, 0],
                       [1, 1, offset + batch, target.shape()[3]])
        for src, dest in zip(other.frame, self.frame):
            copy_slice(src, dest, [0, offset], [1, offset + batch])

    def transition(self, joints, xi_dim, obs_dim, hist):
        state_width = 18 + 2 * joints
        widths = (state_width, state_width, joints, joints, xi_dim, xi_dim, 1)
        data = d.take(self.data, 0, sum(widths))
        if self.history is None:
            # World-model updates consume only the transition, never policy history or frame ids.
            ends = np.cumsum((0, *widths))
            state, next_state, action, xi_norm, alive = (d.take(self.data, int(ends[i]), int(ends[i + 1]))
                                                        for i in (0, 1, 2, 5, 6))
            return Transition(state, next_state, action, None, None, xi_norm, alive, (), ())
        history = d.split(d.cast(self.history, ttnn.float32), *([obs_dim] * hist))
        return Transition(*d.split(data, *widths), self.frame, history)


class StaticCollector:
    def __init__(self, env, bank, policy, world, layout, size, obs_dim, seed, *, io_queue=0):
        self.env, self.bank, self.policy, self.world = env, bank, policy, world
        self.device, self.io_queue = d.context().get_device(), io_queue
        self.joints = env.J
        self.obs_dim, self.xi_dim, self.hist = obs_dim, layout.dim, policy.hist
        self.center, self.scale = (d.leaf(ttnn.from_torch(
            x.reshape(1, 1, 1, -1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d.context().get_device()))
            for x in (layout.center, layout.scale))
        self.data_width = (2 * (18 + 2 * self.joints) + 2 * self.joints + 2 * self.xi_dim + 32) // 32 * 32
        self.host_width = (2 * (18 + 2 * self.joints) + 2 * self.joints + self.xi_dim + 32) // 32 * 32
        self.ingress_constants = None
        if (os.environ.get("BLINKMIMIC_NATIVE_INGRESS", "1") == "1"
                and (self.joints, self.xi_dim, self.host_width, self.data_width) == (29, 33, 256, 288)
                and env.N >= 1024 and env.N % 32 == 0 and self.device.arch() == ttnn.Arch.BLACKHOLE):
            self.ingress_constants = resident_ingress.constants(d.raw(self.center), d.raw(self.scale))
        self.fused_collect_norm = (os.environ.get("BLINKMIMIC_FUSED_COLLECT_NORM", "1") == "1"
                                   and policy.uses_native_history(env.N))
        self.fused_collect_history = (self.fused_collect_norm
                                      and os.environ.get("BLINKMIMIC_FUSED_COLLECT_HISTORY", "1") == "1")
        self.obs_width = (obs_dim + 32) // 32 * 32
        self.history_width = obs_dim * self.hist
        self.history_dtype = (ttnn.bfloat16 if os.environ.get("BLINKMIMIC_BF16_REPLAY_HISTORY") == "1"
                              else ttnn.float32)
        self.frame = (index_storage(env.N), index_storage(env.N))
        self.obs_ingress = row_storage(self.obs_width, env.N)
        self.tr_ingress = row_storage(self.host_width, env.N)
        self.host_obs = torch.zeros((1, 1, env.N, self.obs_width))
        self.host_tr = torch.zeros((1, 1, env.N, self.host_width))
        self.action_egress = row_storage(self.joints, env.N)
        self.history = d.leaf(tile_storage(self.history_width, env.N))
        ttnn.fill(d.raw(self.history), 0.0, output_tensor=d.raw(self.history))
        self.noise = DeviceRng(env.N, env.J, seed)
        self.replay = [ReplaySlot.allocate(env.N, self.data_width, self.history_width, self.history_dtype) for _ in range(size)]
        self.staged = ReplaySlot.allocate(env.N, self.data_width, self.history_width, self.history_dtype)
        self.written = 0
        self.action_noise = 0.0
        self.policy_trace = Trace(self.policy_body)
        self.ingress_trace = Trace(self.ingress_body)

    @property
    def entries(self):
        n = min(self.written, len(self.replay))
        start = self.written - n
        return [self.replay[i % len(self.replay)] for i in range(start, self.written)]

    def policy_body(self):
        with no_grad():
            packed = d.leaf(ttnn.tilize(self.obs_ingress))
            obs = d.take(packed, 0, self.obs_dim)
            if self.fused_collect_history:
                resident_collect_history.advance(d.raw(packed), d.raw(self.history))
            else:
                fresh = ttnn.gt(d.raw(d.take(packed, self.obs_dim, self.obs_dim + 1)), 0)
                history = d.split(self.history, *([self.obs_dim] * self.hist))
                history = (*[d.select(fresh, obs, x) for x in history[1:]], obs)
                assign(self.history, d.cat(*history))
            goal = self.bank.goal(self.frame)
            self.policy.obs_norm.update(obs)
            self.policy.goal_norm.update(goal)
            if self.fused_collect_norm:
                latent = self.policy.encode(goal)
                center, inverse = self.policy.obs_norm.affine()
                decoder_input = resident_collect_normalize.assemble(
                    d.raw(latent), d.raw(self.history), d.raw(center), d.raw(inverse))
                action = d.raw(self.policy.decode_input(d.leaf(decoder_input), goal))
            else:
                action = d.raw(self.policy(history, goal))
            action = ttnn.clip(ttnn.add(action, ttnn.multiply(self.noise.normal(), self.action_noise)), -20.0, 20.0)
            ttnn.copy(ttnn.untilize(action), self.action_egress)

    def ingress_body(self):
        with no_grad():
            packed = ttnn.tilize(self.tr_ingress)
            if self.ingress_constants is not None:
                xi_n, s, s1, action = map(d.leaf, resident_ingress.pack(
                    packed, *self.ingress_constants, d.raw(self.staged.data)))
            else:
                widths = (18 + 2 * self.joints, 18 + 2 * self.joints, self.joints, self.joints, self.xi_dim, 1)
                s, s1, action, prev, xi, alive = d.split(d.take(d.leaf(packed), 0, sum(widths)), *widths)
                xi_n = d.div(d.sub(xi, self.center), self.scale)
                data = d.cat(s, s1, action, prev, xi, xi_n, alive)
                extra = self.data_width - data.shape()[3]
                if extra:
                    data = d.leaf(ttnn.pad(d.raw(data), [(0, 0), (0, 0), (0, 0), (0, extra)], 0.0))
                assign(self.staged.data, data)
            if self.ingress_constants is not None and self.history_dtype != d.raw(self.history).dtype:
                ttnn.typecast(d.raw(self.history), self.history_dtype, output_tensor=d.raw(self.staged.history))
            else:
                assign(self.staged.history, d.cast(self.history, self.history_dtype))
            for src, dest in zip(self.frame, self.staged.frame, strict=True):
                ttnn.copy(src, dest)
            self.world.update_norms(unpack_state(s, self.joints), unpack_state(s1, self.joints), action, xi_n)

    def collect(self, action_noise, timer):
        action = self.prepare_action(action_noise, timer)
        self.record_transition(action, self.step_environment(action, timer), timer)

    def prepare_action(self, action_noise, timer):
        self.action_noise = action_noise
        env = self.env
        with timer.measure("policy_collection"):
            frames = env.f
            put_indices(frames, self.frame[0])
            put_indices(env.motion.clip_end[env.motion.clip_id[frames]], self.frame[1])
            self.host_obs[0, 0, :, :self.obs_dim] = env.observe()
            self.host_obs[0, 0, :, self.obs_dim] = env.ep_step == 0
            put_row(self.host_obs, self.obs_ingress)
            self.policy_trace()
            return ttnn.to_torch(self.action_egress).reshape(env.N, self.joints)

    def step_environment(self, action, timer):
        with timer.measure("mujoco_environment", sync=False):
            return self.env.step(action)

    def record_transition(self, action, tr, timer):
        with timer.measure("replay_ingress_and_normalizers"):
            def state(flat):
                p, r, v, w, q, qd = unflatten_state(flat)
                return torch.cat((p, r.flatten(-2), v, w, q, qd), dim=-1)

            parts = (state(tr["s"]), state(tr["s1"]), action, tr["a_prev"], tr["xi"],
                     (~tr["cut"]).float().reshape(-1, 1))
            width = sum(part.shape[-1] for part in parts)
            torch.cat(parts, dim=-1, out=self.host_tr[0, 0, :, :width])
            # The synchronous action read has already drained the preceding
            # ingress trace, so this staging buffer can be reused on CQ1.
            put_row(self.host_tr, self.tr_ingress, self.io_queue)
            if self.io_queue:
                ttnn.wait_for_event(0, ttnn.record_event(self.device, self.io_queue))
            self.ingress_trace()
            self.replay[self.written % len(self.replay)].copy_from(self.staged)
            self.written += 1

    def close(self):
        self.policy_trace.close()
        self.ingress_trace.close()
