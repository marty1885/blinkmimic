"""Device-resident G1 analytic tracking objective."""

from dataclasses import dataclass
import os

import numpy as np
import ttml
import ttnn

from . import resident_heading as heading_kernels
from . import resident_critic_body, resident_fk_level, resident_observation_frame
from . import resident_body_norm
from . import resident_track_reward
from . import resident_ops as d
from . import resident_product as products
from .resident_model import dot, heading, heading_matrix, heading_vector, invariant, invariant_fields, mm, mv, six_product, transpose, upload


def fields(x):
    return d.split(d.pack_fields(x), *([1] * x.shape()[3]), dim=0)


def unpack(parts):
    return d.unpack_fields(d.cat(*parts, dim=0)) if len(parts) > 1 else d.unpack_fields(parts[0])


def mix(a, b, fn):
    return tuple(fn(x, y) for x, y in zip(a, b, strict=True))


def mv_fields(r, v):
    if products.supported((*r, *v)):
        return products.product(r, v, 3, 3, 1)
    return tuple(dot(r[i:i + 3], v) for i in (0, 3, 6))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (d.sub(d.mul(y, w), d.mul(z, v)),
            d.sub(d.mul(z, u), d.mul(x, w)),
            d.sub(d.mul(x, v), d.mul(y, u)))


def placed_static_product(matrix, weights):
    if not all(heading_kernels.supported(matrix[0], field) for field in matrix):
        return None
    inputs = tuple(map(d.raw, matrix))
    shape = inputs[0].shape
    bodies, inner, columns = weights.shape
    assert shape[0] == 1 and shape[1] == bodies
    pages = ((shape[2] + 31) // 32) * ((shape[3] + 31) // 32)

    def launch(data, constants, k, n):
        bits = tuple(int(value) for value in np.ascontiguousarray(constants, dtype=np.float32).view(np.uint32).flat)
        return heading_kernels.run_tiles(data, 3 * n, "resident_fk_static_product.cpp", (k, n, pages, bodies),
                                        full_dest=True, core_data=bits)

    result = launch(inputs, weights, inner, columns)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(x.get_requires_grad() for x in matrix):
        return tuple(map(d.leaf, result))

    outputs = tuple(map(ttml.autograd.create_tensor, result))

    def backward():
        gradients = tuple(value.get_grad() if value.is_grad_initialized() else ttnn.zeros_like(field)
                          for value, field in zip(outputs, result, strict=True))
        gradients = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                          if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in gradients)
        derivatives = launch(gradients, np.swapaxes(weights, 1, 2), columns, inner)
        for field, derivative in zip(matrix, derivatives, strict=True):
            if field.get_requires_grad():
                field.add_grad(derivative)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links(matrix))
    for value in outputs:
        value.set_node(node)
    return outputs


def placed_hinges(sine, cosine, axes):
    values = (d.raw(sine), d.raw(cosine))
    pages = (values[0].shape[2] // 32) * (values[0].shape[3] // 32)
    result = heading_kernels.run_tiles(values, 9, "resident_fk_hinge.cpp", (0, pages, len(axes)),
                                       full_dest=True, core_data=axes)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not (sine.get_requires_grad() or cosine.get_requires_grad()):
        return tuple(map(d.leaf, result))
    outputs = tuple(map(ttml.autograd.create_tensor, result))

    def backward():
        gradients = tuple(value.get_grad() if value.is_grad_initialized() else ttnn.zeros_like(field)
                          for value, field in zip(outputs, result, strict=True))
        gradients = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                          if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in gradients)
        derivatives = heading_kernels.run_tiles(gradients, 2, "resident_fk_hinge.cpp", (1, pages, len(axes)),
                                               full_dest=True, core_data=axes)
        for field, derivative in zip((sine, cosine), derivatives, strict=True):
            if field.get_requires_grad():
                field.add_grad(derivative)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links((sine, cosine)))
    for value in outputs:
        value.set_node(node)
    return outputs


def placed_fk_motion(position, velocity, angular_velocity, offset, angular_delta):
    inputs = (*position, *velocity, *angular_velocity, *offset, *angular_delta)
    if not all(heading_kernels.supported(inputs[0], field) for field in inputs):
        return None
    fields = tuple(map(d.raw, inputs))
    result = heading_kernels.run_tiles(fields, 9, "resident_fk_motion.cpp", (0,), full_dest=True)
    ctx = d.context()
    if ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED or not any(x.get_requires_grad() for x in inputs):
        outputs = tuple(map(d.leaf, result))
    else:
        outputs = tuple(map(ttml.autograd.create_tensor, result))

        def backward():
            incoming = tuple(value.get_grad() if value.is_grad_initialized() else ttnn.zeros_like(field)
                             for value, field in zip(outputs, result, strict=True))
            gradients = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                              if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in incoming)
            placed = heading_kernels.run_tiles((*gradients, *fields[9:12], *fields[6:9]), 6,
                                             "resident_fk_motion.cpp", (1,), full_dest=True)
            for value, grad in zip(inputs, (*gradients[:6], *placed[3:], *placed[:3], *gradients[6:]), strict=True):
                if value.get_requires_grad():
                    value.add_grad(grad)

        node = ctx.add_backward_node(backward, ttml.autograd.get_links(inputs))
        for value in outputs:
            value.set_node(node)
    return outputs[:3], outputs[3:6], outputs[6:]


def rotate_heading(c, s, row):
    x, y, z = row
    return d.mac(s, d.mul(y, -1), d.mul(c, x)), d.mac(s, x, d.mul(c, y)), z


def group(parts):
    first = parts[0]
    if isinstance(first, tuple):
        return tuple(group(tuple(components)) for components in zip(*parts, strict=True))
    return first if len(parts) == 1 else d.cat(*parts, dim=1)


def member(parts, index):
    if isinstance(parts, tuple):
        return tuple(member(p, index) for p in parts)
    return d.take(parts, index, index + 1, dim=1)


def split_members(parts):
    if isinstance(parts, tuple):
        return tuple(zip(*(split_members(part) for part in parts), strict=True))
    return d.split(parts, *([1] * parts.shape()[1]), dim=1)


def upload_group(values):
    values = np.asarray(values, dtype=np.float32)
    tensor = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(values.reshape(1, len(values), 1, -1)),
                                            new_type=ttnn.float32)
    tensor.set_requires_grad(False)
    return tensor


class BatchedFK:
    """Walk the joint tree in depth order, evaluating siblings together."""

    def __init__(self, parents, joints, axes, offsets, orientations, tracked):
        levels = []
        location = []
        for i, parent in enumerate(parents):
            depth = 0 if parent < 0 else location[parent][0] + 1
            if depth == len(levels):
                levels.append([])
            location.append((depth, len(levels[depth])))
            levels[depth].append(i)
        self.levels = []
        self.tracked = [location[i] for i in tracked]
        for level in levels[1:]:
            parent_slots = [location[parents[i]][1] for i in level]
            joint_slots = [joints[i] for i in level]
            axis = axes[level]
            products = tuple(upload_group(axis[:, i] * axis[:, j])
                             for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))
            axes_columns = tuple(upload_group(axis[:, i]) for i in range(3))
            offset = tuple(upload_group(offsets[level, i]) for i in range(3))
            matrices = orientations[level]
            fixed = None
            if not (matrices == np.eye(3)).all():
                fixed = tuple(upload_group(matrices[:, i, j]) for i in range(3) for j in range(3))
            axis_ids = tuple(int(value) for value in axis.argmax(axis=1))
            canonical = axis_ids if np.array_equal(axis, np.eye(3, dtype=axis.dtype)[list(axis_ids)]) else None
            constants = (axis[..., None], offsets[level, :, None], matrices)
            self.levels.append((parent_slots, joint_slots, axes_columns, products, offset, fixed, canonical, constants))

    def __call__(self, state, packed=False, positions_only=False):
        p, r, v, w, q, qd = state
        components = fields if packed else d.components
        cat_vector = unpack if packed else lambda parts: d.cat(*parts)
        if packed:
            r = fields(d.cat(*r))
        position, rotation = components(p), r
        result = [(position, rotation)] if positions_only else [(position, rotation, components(v), components(w))]
        split_levels = packed and os.environ.get("BLINKMIMIC_FUSE_FK_SPLITS") == "1"
        partitions = [split_members(result[0])] if split_levels else []
        sine = components(d.sin(q))
        cosine = components(d.cos(q))
        qd_columns = None if positions_only else components(qd)
        place_static = packed and os.environ.get("BLINKMIMIC_FUSE_FK_STATIC") == "1"
        fuse_levels = packed and not positions_only and os.environ.get("BLINKMIMIC_FUSE_FK_LEVEL") == "1"
        for parents, joints, axes, coefficients, off, fixed, canonical, constants in self.levels:
            parent_rows = partitions[-1] if split_levels else {i: member(result[-1], i) for i in set(parents)}
            pp, pr, *motion = group([parent_rows[i] for i in parents])
            sr = group([sine[i] for i in joints])
            cr = group([cosine[i] for i in joints])
            if fuse_levels and canonical is not None:
                pv, pw = motion
                speed = group([qd_columns[i] for i in joints])
                placed = resident_fk_level.execute(pr, pp, pv, pw, sr, cr, speed, canonical, constants[1], constants[2])
                if placed is not None:
                    result.append(placed)
                    if split_levels:
                        partitions.append(split_members(placed))
                    continue
            if (packed and canonical is not None and os.environ.get("BLINKMIMIC_FUSE_FK_HINGES") == "1"
                    and heading_kernels.supported(sr, cr) and sr.shape()[2] % 32 == sr.shape()[3] % 32 == 0):
                rotation = placed_hinges(sr, cr, canonical)
            else:
                e = d.mul(d.sub(cr, 1), -1)
                xx, yy, zz, xy, xz, yz = (d.mul(e, product) for product in coefficients)
                sx, sy, sz = (d.mul(sr, axis) for axis in axes)
                rotation = (d.add(cr, xx), d.sub(xy, sz), d.add(xz, sy),
                            d.add(xy, sz), d.add(cr, yy), d.sub(yz, sx),
                            d.sub(xz, sy), d.add(yz, sx), d.add(cr, zz))
            base = pr
            if fixed is not None:
                base = placed_static_product(pr, constants[2]) if place_static else None
                if base is None:
                    base = mm(pr, fixed)
            offset = placed_static_product(pr, constants[1]) if place_static else None
            if offset is None:
                offset = mv_fields(pr, off)
            orientation = mm(base, rotation)
            if positions_only:
                result.append((mix(pp, offset, d.add), orientation))
            else:
                pv, pw = motion
                speed = group([qd_columns[i] for i in joints])
                world_axes = placed_static_product(base, constants[0]) if place_static else None
                if world_axes is None:
                    world_axes = mv_fields(base, axes)
                angular = tuple(d.mul(x, speed) for x in world_axes)
                placed = (placed_fk_motion(pp, pv, pw, offset, angular)
                          if packed and os.environ.get("BLINKMIMIC_FUSE_FK_MOTION") == "1" else None)
                if placed is None:
                    placed = mix(pp, offset, d.add), mix(pv, cross(pw, offset), d.add), mix(pw, angular, d.add)
                result.append((placed[0], orientation, placed[1], placed[2]))
            if split_levels:
                partitions.append(split_members(result[-1]))
        tracked = group([partitions[level][index] if split_levels else member(result[level], index)
                         for level, index in self.tracked])
        if positions_only:
            return cat_vector(tracked[0])
        bp, br, bv, bw = tracked
        if packed:
            return bp, br, bv, bw
        return cat_vector(bp), br, cat_vector(bv), cat_vector(bw)


def angle_error(a, b):
    if products.supported((*a, *b)):
        trace, = products.product(a, b, 1, 9, 1)
    else:
        trace = d.sum_dim(d.mul(d.cat(*a), d.cat(*b)), 3)
    from . import resident_angle_loss

    fused = resident_angle_loss.squared(trace)
    if fused is not None:
        return fused
    return d.square(d.acos(d.clip(d.mul(d.sub(trace, 1), 0.5), -1 + 1e-6, 1 - 1e-6)))


def square_norm(x):
    return d.sum_dim(d.square(x), 3)


def add_all(values):
    total = values[0]
    for value in values[1:]:
        total = d.add(total, value)
    return total


@dataclass
class Reference:
    p: object
    r: tuple
    q: object
    bodies: tuple
    goal: object
    contact: tuple
    packed_bodies: bool = False


class Task:
    def __init__(self, mdp, kin, w_contact, dt=0.02):
        self.fk = BatchedFK(kin.parent, kin.joint_idx, kin.axes.numpy(), kin.off_p.numpy(), kin.off_R.numpy(), kin.tracked_idx)
        self.default_q = upload(mdp.default_q)
        self.lo, self.hi = upload(mdp.soft_lo), upload(mdp.soft_hi)
        self.noise = upload(mdp.obs_noise)
        self.feet = mdp.feet
        self.w_contact, self.dt = w_contact, dt
        self.cfg = mdp.cfg

    @staticmethod
    def observation_frame(state, rotation):
        _, r, velocity, angular, _, _ = state
        rt = transpose(r)
        v, w = (value if isinstance(value, tuple) else d.components(value) for value in (velocity, angular))
        sources = tuple(value for i in range(3) for value in (v[i], w[i], rotation[3 * i], rotation[3 * i + 1]))
        if not products.supported((*rt, *sources)):
            return None
        if os.environ.get("BLINKMIMIC_PACKED_OBSERVATION_FRAME", "1") == "1":
            packed = resident_observation_frame.assemble(rt, sources)
            if packed is not None:
                return packed[:2], packed[2]
        mapped = products.product(rt, sources, 3, 3, 4)
        velocities = (d.cat(*mapped[::4]), d.cat(*mapped[1::4]))
        relative = d.cat(*(mapped[index] for index in (2, 3, 6, 7, 10, 11)))
        return velocities, relative

    def obs(self, state, previous, xi, rotation, noise=True, frame=None):
        _, r, _, w, q, qd = state
        rt = transpose(r)
        dq0 = d.take(xi, 1, 1 + q.shape()[3])
        angular, relative = (mv(rt, w), six_product(rt, rotation)) if frame is None else (frame[0][1], frame[1])
        obs = d.cat(d.sub(d.sub(q, self.default_q), dq0), qd, angular,
                    d.mul(d.cat(*r[6:]), -1), previous, relative)
        if noise is True:
            random = ttnn.rand(obs.shape(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               device=d.context().get_device(), low=-1.0, high=1.0)
            obs = d.add(obs, d.leaf(ttnn.multiply(random, d.raw(self.noise))))
        elif noise is not False:
            obs = d.add(obs, d.mul(d.sub(d.mul(noise, 2), 1), self.noise))
        return obs

    def _reanchor(self, state, ref):
        p, r, *_ = state
        x, y = dot(r[:3], ref.r[:3]), dot(r[3:6], ref.r[:3])
        inv = d.reciprocal(d.sqrt(d.add(d.add(d.square(x), d.square(y)), 1e-9)))
        c, s = d.mul(x, inv), d.mul(y, inv)
        anchor = d.cat(d.take(p, 0, 2), d.take(ref.p, 2, 3))
        ref_p = ref.bodies[0]
        position = d.add(anchor, heading_vector(c, s, d.sub(ref_p, ref.p)))
        return position, c, s

    def position_errors(self, state, ref):
        position, _, _ = self._reanchor(state, ref)
        rows = state[0].shape()[2]
        if os.environ.get("BLINKMIMIC_PACK_START_FK") != "1" or rows < 1024 or rows % 32:
            return d.sub(position, self.fk(state, positions_only=True))
        extra = (-rows) % 1024
        p, r, v, w, q, qd = state
        if extra:
            def pad(field):
                return d.op(lambda raw: ttnn.pad(raw, [(0, 0), (0, 0), (0, extra), (0, 0)], 0.0),
                            lambda grad, *_: (d.raw_slice(grad, 0, rows, 2),), field)

            p, r, q = pad(p), tuple(map(pad, r)), pad(q)
        predicted = self.fk((p, r, v, w, q, qd), packed=True, positions_only=True)
        predicted = d.take(predicted, 0, rows, dim=2)
        return d.sub(position, predicted)

    def body_features(self, state, ref):
        position, c, s = self._reanchor(state, ref)
        bodies = self.fk(state)
        ref_r = d.components(ref.bodies[1])
        return d.sub(position, bodies[0]), heading_matrix(c, s, ref_r), bodies

    def rewards(self, state, ref, action, previous, features):
        c = self.cfg
        p, r, _, _, q, _ = state
        errors, rotations, (bp, br, bv, bw) = features
        _, _, rv, rw = ref.bodies
        n = errors.shape()[1]
        e_pos = d.div(d.sum_dim(square_norm(errors), 1), n)
        e_ori = d.div(d.sum_dim(angle_error(rotations, br), 1), n)
        e_lv = d.div(d.sum_dim(square_norm(d.sub(rv, bv)), 1), n)
        e_av = d.div(d.sum_dim(square_norm(d.sub(rw, bw)), 1), n)
        contacts = [(d.take(member(bp, i), 2, 3), square_norm(d.take(member(bv, i), 0, 2)))
                    for i in self.feet] if self.w_contact else ()
        return self.reward_terms(state, ref, action, previous, (e_pos, e_ori, e_lv, e_av), contacts)

    def body_reward(self, state, ref, action, previous, *, keep_packed_errors=False):
        p, r, *_ = state
        # Tiny batches keep the original representation. A full imagined
        # horizon has enough lanes to fill the packed FP32 tiles.
        if p.shape()[2] % 1024 or os.environ.get("BLINKMIMIC_PACKED_GEOMETRY") == "0":
            features = self.body_features(state, ref)
            return features[0], self.rewards(state, ref, action, previous, features)

        x, y = dot(r[:3], ref.r[:3]), dot(r[3:6], ref.r[:3])
        inv = d.reciprocal(d.sqrt(d.add(d.add(d.square(x), d.square(y)), 1e-9)))
        c, s = fields(d.cat(d.mul(x, inv), d.mul(y, inv)))
        root = fields(ref.p)
        anchor = (*fields(d.take(p, 0, 2)), root[2])
        bp, br, bv, bw = self.fk(state, packed=True)
        ref_p, ref_r, ref_v, ref_w = ref.bodies if ref.packed_bodies else tuple(fields(t) for t in ref.bodies)
        from . import resident_body_anchor

        errors = resident_body_anchor.errors(bp, ref_p, root, anchor, c, s)
        if errors is None:
            shifted = rotate_heading(c, s, mix(ref_p, root, d.sub))
            errors = mix(mix(anchor, shifted, d.add), bp, d.sub)
        rot_error = angle_error(heading_matrix(c, s, ref_r), br)
        n = len(self.fk.tracked)

        fuse_body_norm = os.environ.get("BLINKMIMIC_FUSED_BODY_NORM", "1") == "1"

        def norm(parts, reference=()):
            if fuse_body_norm:
                fused = resident_body_norm.squared_norm(parts, reference)
                if fused is not None:
                    return fused
            difference = mix(reference, parts, d.sub) if reference else parts
            return add_all([d.square(part) for part in difference])

        def body_mean(error):
            return d.unpack_fields(d.div(d.sum_dim(error, 1), n))

        terms = tuple(body_mean(t) for t in (
            norm(errors), rot_error, norm(bv, ref_v), norm(bw, ref_w),
        ))
        contacts = [(d.unpack_fields(member(bp[2], i)), d.unpack_fields(norm(member(bv[:2], i))))
                    for i in self.feet] if self.w_contact else ()
        position_errors = errors if keep_packed_errors else unpack(errors)
        return position_errors, self.reward_terms(state, ref, action, previous, terms, contacts)

    @staticmethod
    def position_error_rows(errors, start, end):
        if isinstance(errors, tuple):
            # Packed planes store 32 consecutive environments on each row.
            subset = tuple(d.take(field, start // 32, end // 32, dim=2) for field in errors)
            return unpack(subset)
        return d.take(errors, start, end, dim=2)

    def reward_terms(self, state, ref, action, previous, terms, contacts):
        c = self.cfg
        p, r, _, _, q, _ = state
        e_pos, e_ori, e_lv, e_av = terms
        e_rp, e_ro = square_norm(d.sub(ref.p, p)), angle_error(ref.r, r)
        errors = (e_pos, e_ori, e_lv, e_av, e_rp, e_ro)
        scales = tuple(-1 / std**2 for std in (
            c.body_pos_std, c.body_ori_std, c.body_linvel_std, c.body_angvel_std, c.root_pos_std, c.root_ori_std,
        ))
        fuse_track = os.environ.get("BLINKMIMIC_FUSED_TRACK_REWARD", "1") == "1"

        def tracking():
            weights = (1, 1, 1, 1, 0.5, 0.5)
            return add_all([d.mul(d.exp(d.mul(e, s)), w) for e, s, w in zip(errors, scales, weights, strict=True)])

        track = None if fuse_track else tracking()
        rate = d.mul(square_norm(d.sub(action, previous)), c.w_action_rate)
        limit = d.mul(d.sum_dim(d.add(d.relu(d.sub(q, self.hi)), d.relu(d.sub(self.lo, q))), 3), c.w_joint_limit)
        penalties = (rate, limit)
        if self.w_contact:
            contacts_reward = []
            for (height, slip), actual in zip(contacts, ref.contact, strict=True):
                sim = d.sigmoid(d.mul(d.sub(height, 0.045), -200))
                contacts_reward.append(d.add(d.sub(d.mul(d.exp(d.mul(slip, -1 / 0.3**2)), actual),
                                                   d.square(d.sub(sim, actual))), 1))
            penalties += (d.mul(add_all(contacts_reward), self.w_contact / len(contacts_reward)),)
        if fuse_track:
            combined = resident_track_reward.track(errors, penalties, scales, self.dt)
            if combined is not None:
                return combined
            track = tracking()
        return d.mul(add_all((track, *penalties)), self.dt)

    def survival(self, state, ref):
        p, r, *_ = state
        if not isinstance(p, tuple):
            from . import resident_survival

            fused = resident_survival.survival(p, r[8], ref.p, ref.r[8],
                                               self.cfg.term_height, self.cfg.term_tilt)
            if fused is not None:
                return fused
        height = d.absval(d.sub(d.take(ref.p, 2, 3), d.take(p, 2, 3)))
        tilt = d.absval(d.sub(ref.r[8], r[8]))
        return d.mul(d.sigmoid(d.mul(d.sub(height, self.cfg.term_height), -50)),
                     d.sigmoid(d.mul(d.sub(tilt, self.cfg.term_tilt), -25)))

    def critic_input(self, state, ref, xi, errors, *, pack_targets=False, split_fields=False):
        p, r, _, _, q, _ = state
        if isinstance(p, tuple):
            p = d.cat(*p)
        c, s = heading(r)
        s = d.mul(s, -1)
        if isinstance(errors, tuple):
            packed_c, packed_s = fields(d.cat(c, s))
            angles = rotate_heading(packed_c, packed_s, errors)
            tensors = tuple(map(d.raw, angles))
            if (pack_targets and os.environ.get("BLINKMIMIC_CRITIC_BODY_PACK", "1") == "1"
                    and resident_critic_body.supported(tensors)):
                body = d.leaf(resident_critic_body.pack(tensors))
            else:
                body = d.flatten_bodies(unpack(angles))
        else:
            body = d.flatten_bodies(heading_vector(c, s, errors))
        own_state = (invariant_fields(state) if os.environ.get("BLINKMIMIC_ACTOR_FLAT_CRITIC_FEATURES", "0") == "1"
                     else (invariant(state),))
        features = (*own_state, d.sub(ref.q, q), body,
                    heading_vector(c, s, d.sub(ref.p, p)), six_product(transpose(r), ref.r), xi, ref.goal)
        return features if split_fields else d.cat(*features)
