"""Native MuJoCo physics for a CPU host paired with Blackhole MLPs."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import ctypes
import os
from pathlib import Path
from time import perf_counter_ns
import weakref
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from .dr import _match
from .g1.g1_constants import _kd, _kp, motor_of
from .rotations import mat_to_quat, quat_to_mat

def _load_batch():
    library = Path(__file__).with_name("_native_batch.so")
    if os.environ.get("BLINKMIMIC_NATIVE_BATCH", "1") == "0" or not library.is_file():
        return None
    batch = ctypes.CDLL(str(library))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    batch.blinkmimic_step_batch.argtypes = (ptr, ptr, ptr, ptr, integer, integer, integer)
    batch.blinkmimic_step_batch.restype = None
    batch.blinkmimic_read_batch.argtypes = (ptr, ptr, integer, ptr, ptr)
    batch.blinkmimic_read_batch.restype = None
    return batch


def _model_pool_api(batch):
    if batch is None:
        raise RuntimeError("Shared MuJoCo models require blackhole-port/build-native-batch.sh")
    ptr, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    signatures = (
        ("blinkmimic_create_model_pool", (ptr, integer), ptr),
        ("blinkmimic_destroy_model_pool", (ptr,), None),
        ("blinkmimic_model_pool_add", (ptr, ptr, integer, real, real, real, real), ptr),
        ("blinkmimic_reset_models", (ptr, ptr, ptr, integer, ptr, ptr, ptr), None),
        ("blinkmimic_forward_models", (ptr, ptr, integer), None),
    )
    for name, args, result in signatures:
        function = getattr(batch, name)
        function.argtypes = args
        function.restype = result


class NativePhysics:
    """Run the stock G1 physics and domain randomization without a CUDA runtime."""

    def __init__(self, robot, count, xi, randomize, dt):
        if (robot.name != "g1" or any(
            getattr(robot.dr, name) for name in (
                "friction_geoms", "com_mass_range", "link_mass_range", "solref_geoms",
                "pd_gain_scale", "armature_range", "damping_range", "push_interval_s",
            )
        )):
            raise ValueError("Native CPU simulation supports the stock G1 domain randomization")
        self.randomize = randomize
        self.step_ns = 0
        workers = min(max(1, int(os.environ.get("BLINKMIMIC_SIM_THREADS", "1"))), count)
        self.executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        chunk = (count + workers - 1) // workers
        self.world_ranges = [(start, min(start + chunk, count)) for start in range(0, count, chunk)]
        self.offset_half = torch.tensor(_match(robot.dr.joint_offset, robot.joint_names))
        path = Path(robot.mjcf_path)
        spec = ET.parse(path).getroot()
        compiler = spec.find("compiler")
        compiler.set("meshdir", str(path.parent / compiler.get("meshdir", ".")))
        if os.environ.get("BLINKMIMIC_SIM_DISCARD_VISUAL", "0") == "1":
            compiler.set("discardvisual", "true")
        world = spec.find("worldbody")
        for geom in world.iter("geom"):
            if geom.get("contype") != "0" or geom.get("conaffinity") not in ("0", None):
                geom.set("contype", "0")
                geom.set("conaffinity", "1")
        ground_friction = robot.dr.friction_range[0] if randomize else 1.0
        ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .01",
                      contype="1", conaffinity="0", friction=f"{ground_friction} .005 .0001")
        options = spec.find("option")
        if options is None:
            options = ET.SubElement(spec, "option")
        for key, value in dict(timestep=str(dt), integrator="implicitfast", cone="pyramidal",
                               solver="Newton", iterations="100", ls_iterations="50",
                               tolerance="1e-6", ccd_iterations="35").items():
            options.set(key, value)
        actuators = ET.SubElement(spec, "actuator")
        joints = {joint.get("name"): joint for joint in world.iter("joint")}
        for name in robot.joint_names:
            effort, _, armature = motor_of(name)
            joints[name].set("armature", str(armature))
            ET.SubElement(actuators, "position", name=name, joint=name, kp=str(_kp(armature)),
                          kv=str(_kd(armature)), forcelimited="true", forcerange=f"{-effort} {effort}")

        self.models, self.data = [], []
        xml = ET.tostring(spec, encoding="unicode")
        if randomize:
            xi[:, 0].uniform_(*robot.dr.friction_range)
            for i, bounds in enumerate(robot.com_range, start=1 + robot.num_joints):
                xi[:, i].uniform_(*bounds)
        else:
            xi[:, 0] = 1.0
        self.template = mujoco.MjModel.from_xml_string(xml)
        self.batch = _load_batch()
        self.shared_models = os.environ.get("BLINKMIMIC_SIM_SHARED_MODELS", "0") == "1"
        com_body = self.template.body(robot.com_body).id
        model_ptrs = []
        if self.shared_models:
            _model_pool_api(self.batch)
            pool = self.batch.blinkmimic_create_model_pool(self.template._address, count)
            if not pool:
                raise RuntimeError("Could not allocate the shared MuJoCo model buffer")
            self._pool_cleanup = weakref.finalize(self, self.batch.blinkmimic_destroy_model_pool, pool)

        for i in range(count):
            if self.shared_models:
                data = mujoco.MjData(self.template)
                ptr = self.batch.blinkmimic_model_pool_add(
                    pool, data._address, com_body, xi[i, 0].item(), *xi[i, 1 + robot.num_joints:].tolist())
                if not ptr:
                    raise RuntimeError(f"Could not map MuJoCo model {i}")
                model_ptrs.append(ptr)
            else:
                model = copy(self.template)
                data = mujoco.MjData(model)
                model.geom_friction[model.geom_bodyid != 0, 0] = xi[i, 0].item()
                model.body_ipos[com_body] += xi[i, 1 + robot.num_joints:].numpy()
                mujoco.mj_setConst(model, data)
                self.models.append(model)
            self.data.append(data)

        self.qadr = np.array([self.template.joint(n).qposadr.item() for n in robot.joint_names])
        self.vadr = np.array([self.template.joint(n).dofadr.item() for n in robot.joint_names])

        if self.batch is not None:
            pointer_array = ctypes.c_void_p * count
            if not self.shared_models:
                model_ptrs = [model._address for model in self.models]
            self.model_ptrs = pointer_array(*model_ptrs)
            self.data_ptrs = pointer_array(*(data._address for data in self.data))

    def state(self):
        if self.batch is None:
            pos = torch.tensor(np.stack([d.qpos for d in self.data]), dtype=torch.float32)
            vel = torch.tensor(np.stack([d.qvel for d in self.data]), dtype=torch.float32)
        else:
            model = self.template
            pos = torch.empty((len(self.data), model.nq), dtype=torch.float32)
            vel = torch.empty((len(self.data), model.nv), dtype=torch.float32)
            self.batch.blinkmimic_read_batch(model._address, self.data_ptrs, len(self.data),
                                           pos.data_ptr(), vel.data_ptr())
        R = quat_to_mat(pos[:, 3:7])
        omega = (R @ vel[:, 3:6, None]).squeeze(-1)
        return pos[:, :3], R, vel[:, :3], omega, pos[:, self.qadr], vel[:, self.vadr]

    def reset(self, ids, p, R, v, w, q, qd, xi):
        root_q = torch.cat((p, mat_to_quat(R)), -1).numpy()
        root_v = torch.cat((v, (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)), -1).numpy()
        q, qd = q.numpy(), qd.numpy()
        if self.shared_models:
            # G1 has a free root and only scalar joints.
            model = self.template
            positions = np.zeros((len(ids), model.nq), dtype=np.float32)
            velocities = np.zeros((len(ids), model.nv), dtype=np.float32)
            positions[:, :7], positions[:, self.qadr] = root_q, q
            velocities[:, :6], velocities[:, self.vadr] = root_v, qd
            idx = ids.to(dtype=torch.int64).contiguous()
            target = np.ascontiguousarray(q, dtype=np.float32)
            self.batch.blinkmimic_reset_models(self.model_ptrs, self.data_ptrs, idx.data_ptr(), len(ids),
                                             positions.ctypes.data, velocities.ctypes.data, target.ctypes.data)
        else:
            for j, i in enumerate(ids.tolist()):
                model, data = self.models[i], self.data[i]
                mujoco.mj_resetData(model, data)
                data.qpos[:7], data.qpos[self.qadr] = root_q[j], q[j]
                data.qvel[:6], data.qvel[self.vadr] = root_v[j], qd[j]
                data.ctrl[:] = q[j]
                mujoco.mj_forward(model, data)
        if self.randomize:
            xi[ids, 1:1 + q.shape[-1]] = torch.empty_like(xi[ids, 1:1 + q.shape[-1]]).uniform_(-1, 1) * self.offset_half

    def _step_worlds(self, start, stop, targets, substeps, active):
        for idx in range(start, stop):
            if active is not None and not active[idx]:
                continue
            data = self.data[idx]
            data.ctrl[:] = targets[idx]
            mujoco.mj_step(self.models[idx], data, nstep=substeps)

    def step(self, targets, substeps, active=None):
        start = perf_counter_ns()
        if self.batch is None:
            targets = targets.numpy()
            active = active.numpy() if active is not None else None

            def run(start, stop):
                self._step_worlds(start, stop, targets, substeps, active)
        else:
            targets = targets.to(dtype=torch.float32).contiguous()
            active = active.to(dtype=torch.uint8).contiguous() if active is not None else None

            def run(start, stop):
                self.batch.blinkmimic_step_batch(
                    self.model_ptrs, self.data_ptrs, targets.data_ptr(),
                    active.data_ptr() if active is not None else None, start, stop, substeps)

        if self.executor is None:
            run(0, len(self.data))
        else:
            tasks = [self.executor.submit(run, lo, hi) for lo, hi in self.world_ranges]
            for task in tasks:
                task.result()
        self.step_ns += perf_counter_ns() - start

    def forward(self):
        if self.shared_models:
            self.batch.blinkmimic_forward_models(self.model_ptrs, self.data_ptrs, len(self.data))
        else:
            for model, data in zip(self.models, self.data, strict=True):
                mujoco.mj_forward(model, data)
