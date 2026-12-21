"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

import numpy as np
import torch

from .robot import RobotSpec
from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str, batch_tree: bool = False):

        import mujoco

        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        tracked = robot.tracked_bodies
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                continue  # fixed links are merged visually only; none are tracked
            jid = m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                while pb not in mj_to_local:  # skip fixed parents
                    raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[m.joint(jid).name])
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)
        self.depth_batches = self._depth_batches() if batch_tree else None

    def _depth_batches(self):
        depths = []
        groups = []
        for body, parent in enumerate(self.parent):
            depth = 0 if parent < 0 else depths[parent] + 1
            depths.append(depth)
            if depth == len(groups):
                groups.append([])
            groups[depth].append(body)

        def index(values):
            return torch.tensor(values, device=self.device, dtype=torch.long)

        steps = []
        for previous, group in zip(groups[:-1], groups[1:], strict=True):
            body_index = index(group)
            parent_index = index([previous.index(self.parent[i]) for i in group])
            joint_index = index([self.joint_idx[i] for i in group])
            steps.append((parent_index, joint_index, self.axes[body_index], self.off_p[body_index], self.off_R[body_index]))
        order = [i for group in groups for i in group]
        return len(groups[0]), steps, index([order.index(i) for i in self.tracked_idx]), index([order.index(i) for i in range(self.num_bodies)])

    def _by_depth(self, p, R, q, v=None, w=None, qd=None, all_bodies: bool = False):
        roots, steps, tracked, original_order = self.depth_batches
        velocities = v is not None
        positions = [p.unsqueeze(-2).expand(*p.shape[:-1], roots, 3)]
        rotations = [R.unsqueeze(-3).expand(*R.shape[:-2], roots, 3, 3)]
        if velocities:
            linear = [v.unsqueeze(-2).expand(*v.shape[:-1], roots, 3)]
            angular = [w.unsqueeze(-2).expand(*w.shape[:-1], roots, 3)]
        for parents, joints, axes, offsets, orientations in steps:
            R_parent = rotations[-1].index_select(-3, parents)
            p_parent = positions[-1].index_select(-2, parents)
            p_current = p_parent + mv3(R_parent, offsets)
            R_offset = mm3(R_parent, orientations)
            R_current = mm3(R_offset, axis_angle_to_mat(axes, q.index_select(-1, joints)))
            positions.append(p_current)
            rotations.append(R_current)
            if velocities:
                w_parent = angular[-1].index_select(-2, parents)
                v_parent = linear[-1].index_select(-2, parents)
                angular.append(w_parent + mv3(R_offset, axes) * qd.index_select(-1, joints).unsqueeze(-1))
                linear.append(v_parent + torch.cross(w_parent, p_current - p_parent, dim=-1))
        order = original_order if all_bodies else tracked
        p_out = torch.cat(positions, dim=-2).index_select(-2, order)
        if not velocities:
            return p_out
        return (p_out, torch.cat(rotations, dim=-3).index_select(-3, order),
                torch.cat(linear, dim=-2).index_select(-2, order), torch.cat(angular, dim=-2).index_select(-2, order))

    def positions(self, p, R, v, w, q, qd):
        if self.depth_batches is None:
            return self.forward(p, R, v, w, q, qd)[0]
        return self._by_depth(p, R, q)

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        if self.depth_batches is not None:
            return self._by_depth(p, R, q, v, w, qd, all_bodies)
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )
