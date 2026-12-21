"""Training updates that consume and return device tensors."""

from dataclasses import dataclass
from math import sqrt
import os

import ttml
import ttnn

from . import resident_ops as d, resident_actor_obs, resident_adam, resident_affine, resident_gradient_norm
from . import resident_grouped_pointwise, resident_masked_loss
from . import resident_return_scan as return_scan
from .resident_model import frozen, no_grad, state_error, unpack_state
from .resident_state_tape import ActionTape, StateTape


@dataclass
class Transition:
    state: object
    next_state: object
    action: object
    previous: object
    xi: object
    xi_norm: object
    alive: object
    frame: object
    history: tuple


def clear_gradients(params):
    for param in params.values():
        param.set_requires_grad(False)
        param.set_requires_grad(True)


class DeviceAdam:
    """Adam with device beta powers, allowing one trace to span many updates."""

    def __init__(self, params, lr, beta1, beta2):
        self.params = params
        self.lr, self.beta1, self.beta2 = lr, beta1, beta2
        self.m = {k: ttnn.zeros_like(d.raw(p)) for k, p in params.items()}
        self.v = {k: ttnn.zeros_like(d.raw(p)) for k, p in params.items()}
        dev = d.context().get_device()
        self.pow1, self.pow2 = (
            ttnn.ones([1, 1, 1, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            for _ in range(2)
        )

    def zero_grad(self):
        clear_gradients(self.params)

    def can_scale_in_step(self, gradients):
        return (os.environ.get("BLINKMIMIC_NATIVE_ADAM", "1") == "1"
                and os.environ.get("BLINKMIMIC_FUSED_ADAM_GRADIENT_SCALE", "0") == "1"
                and all(g.dtype == ttnn.float32 and resident_adam.supported((d.raw(p), g))
                        for p, g in gradients))

    def step(self, *, scale=None):
        ttnn.multiply(self.pow1, self.beta1, output_tensor=self.pow1)
        ttnn.multiply(self.pow2, self.beta2, output_tensor=self.pow2)
        correction = ttnn.sqrt(ttnn.rsub(self.pow2, 1.0))
        rate = ttnn.multiply(ttnn.multiply(correction, self.lr), ttnn.reciprocal(ttnn.rsub(self.pow1, 1.0)))
        eps = ttnn.multiply(correction, 1e-8)
        native = os.environ.get("BLINKMIMIC_NATIVE_ADAM", "1") == "1"
        entries = []
        for key, param in self.params.items():
            if not param.is_grad_initialized():
                continue
            weight, grad = d.raw(param), param.get_grad()
            if grad.dtype != ttnn.float32 and os.environ.get("BLINKMIMIC_ADAM_DIRECT_BF16", "1") != "1":
                grad = ttnn.typecast(grad, ttnn.float32)
            m, v = self.m[key], self.v[key]
            entry = weight, grad, m, v
            if native and resident_adam.supported(entry):
                entries.append(entry)
                continue
            grad = ttnn.typecast(grad, ttnn.float32)
            ttnn.add(ttnn.multiply(m, self.beta1), ttnn.multiply(grad, 1 - self.beta1), output_tensor=m)
            ttnn.add(ttnn.multiply(v, self.beta2), ttnn.multiply(ttnn.square(grad), 1 - self.beta2), output_tensor=v)
            norm = ttnn.reciprocal(ttnn.add(ttnn.sqrt(v), eps))
            ttnn.subtract(weight, ttnn.multiply(ttnn.multiply(m, norm), rate), output_tensor=weight)
        if entries:
            resident_adam.step(entries, rate, eps, self.beta1, self.beta2, scale=scale)

    def finish(self):
        self.zero_grad()


def adam(params, lr, beta1=0.9, beta2=0.999, traced=False):
    if traced:
        return DeviceAdam(params, lr, beta1, beta2)
    return ttml.optimizers.AdamW(
        params, ttml.optimizers.AdamWConfig.make(lr, beta1, beta2, 1e-8, 0.0))


class MuonAdam:
    """BlinkMimic's hidden-matrix Muon with TTML Adam for the remaining weights."""

    def __init__(self, parameters, nets, lr, beta1, beta2, traced=False):
        adam_params = ttml.NamedParameters()
        hidden = {name for net in nets for name in net.hidden_weights}
        self.muon = {}
        self.momentum = {}
        self.lr = lr
        for name, param in parameters.items():
            if name in hidden:
                self.muon[name] = param
                self.momentum[name] = ttnn.zeros_like(d.raw(param))
            else:
                adam_params[name] = param
        self.adam = adam(adam_params, lr, beta1, beta2, traced)
        self.traced = traced

    def zero_grad(self):
        self.adam.zero_grad()
        for param in self.muon.values():
            param.set_requires_grad(False)
            param.set_requires_grad(True)

    @staticmethod
    def orthogonalize(x):
        x = ttnn.typecast(x, ttnn.bfloat16)
        transposed = x.shape[2] > x.shape[3]
        if transposed:
            x = ttnn.transpose(x, -2, -1)
        promoted = ttnn.typecast(x, ttnn.float32)
        norm = ttnn.sqrt(ttnn.sum(ttnn.square(promoted), dim=[2, 3], keepdim=True))
        inv_norm = ttnn.reciprocal(ttnn.add(norm, 1e-7))
        x = ttnn.typecast(ttnn.multiply(promoted, inv_norm), ttnn.bfloat16)
        fused = os.environ.get("BLINKMIMIC_FUSED_MUON_POINTWISE", "0") == "1"
        native_polynomial = (
            os.environ.get("BLINKMIMIC_MUON_ROUNDED_POLYNOMIAL", "0") == "1"
            and x.device().arch() == ttnn.Arch.BLACKHOLE
            and resident_grouped_pointwise.supported(x, ttnn.bfloat16)
        )

        def polynomial(a, b, correction):
            from . import resident_heading

            return resident_heading.run_tiles(
                (a, b), 1, "resident_muon_polynomial.cpp", (int(correction),),
                dtype=ttnn.bfloat16, unpack_sfpu=True, scratch=((8, 2),),
            )[0]

        transpose_reader = os.environ.get("BLINKMIMIC_MUON_TRANSPOSE_READER", "1") == "1"
        for _ in range(5):
            gram = (ttnn.matmul(x, x, transpose_b=True) if transpose_reader
                    else ttnn.matmul(x, ttnn.transpose(x, -2, -1)))
            if native_polynomial:
                correction = polynomial(gram, ttnn.matmul(gram, gram), True)
                x = polynomial(x, ttnn.matmul(correction, x), False)
            elif fused:
                correction = ttnn.add(
                    gram, ttnn.matmul(gram, gram),
                    input_tensor_a_activations=[d.P(d.U.MUL_UNARY_SFPU, -4.7750)],
                    input_tensor_b_activations=[d.P(d.U.MUL_UNARY_SFPU, 2.0315)],
                )
                x = ttnn.add(x, ttnn.matmul(correction, x),
                             input_tensor_a_activations=[d.P(d.U.MUL_UNARY_SFPU, 3.4445)])
            else:
                correction = ttnn.add(ttnn.multiply(gram, -4.7750), ttnn.multiply(ttnn.matmul(gram, gram), 2.0315))
                x = ttnn.add(ttnn.multiply(x, 3.4445), ttnn.matmul(correction, x))
        return ttnn.transpose(x, -2, -1) if transposed else x

    def step(self):
        for name, param in self.muon.items():
            gradient = ttnn.typecast(param.get_grad(), ttnn.float32)
            if os.environ.get("BLINKMIMIC_FUSED_MUON_POINTWISE", "0") == "1":
                coefficient = [d.P(d.U.MUL_UNARY_SFPU, 0.95)]
                innovation = ttnn.multiply(gradient, 0.05)
                momentum = ttnn.add(self.momentum[name], innovation, input_tensor_a_activations=coefficient,
                                    output_tensor=self.momentum[name])
                lookahead = ttnn.add(innovation, momentum, input_tensor_b_activations=coefficient)
            else:
                momentum = ttnn.add(ttnn.multiply(self.momentum[name], 0.95), ttnn.multiply(gradient, 0.05))
                ttnn.copy(momentum, self.momentum[name])
                lookahead = ttnn.add(ttnn.multiply(gradient, 0.05), ttnn.multiply(momentum, 0.95))
            direction = self.orthogonalize(lookahead)
            value = d.raw(param)
            lr = self.lr * 0.2 * sqrt(max(value.shape[2], value.shape[3]))
            ttnn.subtract(value, ttnn.multiply(ttnn.typecast(direction, value.dtype), lr), output_tensor=value)
        self.adam.step()

    def finish(self):
        if self.traced:
            self.zero_grad()


def model_optimizer(name, params, nets, lr, beta1=0.9, beta2=0.999, traced=False):
    if name == "muon":
        return MuonAdam(params, nets, lr, beta1, beta2, traced)
    if name == "adam":
        return adam(params, lr, beta1, beta2, traced)
    raise ValueError(f"Unsupported optimizer {name!r}")


def combine_params(*nets):
    params = ttml.NamedParameters()
    for net in nets:
        for name, param in net.parameters.items():
            params[name] = param
    return params


def detach(tensor):
    return d.leaf(d.raw(tensor))


def optimize(loss, optimizer, parameters, clip_value=0.0, deferred=(), mark=None):
    optimizer.zero_grad()
    if os.environ.get("BLINKMIMIC_BATCH_BACKWARD_FAN_IN", "0") == "1":
        from ._blinkmimic_norm import backward_with_gradient_batches

        backward_with_gradient_batches(loss, resident_grouped_pointwise.accumulate_pending)
    else:
        loss.backward()
    if mark is not None:
        mark("policy_backward")
    for layer in deferred:
        if layer is not None:
            layer.accumulate()
    if mark is not None:
        mark("policy_parameter_gradients")
    gradients = [(p, p.get_grad()) for p in parameters.values() if p.is_grad_initialized()]
    float_gradients = None
    total = None
    if os.environ.get("BLINKMIMIC_FUSED_GRADIENT_NORM", "0") == "1":
        if os.environ.get("BLINKMIMIC_DIRECT_GRADIENT_NORM", "1") == "1":
            total = resident_gradient_norm.sum_squares(tuple(g for _, g in gradients))
        else:
            float_gradients = tuple(ttnn.typecast(g, ttnn.float32) for _, g in gradients)
            total = resident_gradient_norm.sum_squares(float_gradients)
    if total is None:
        if float_gradients is None:
            float_gradients = tuple(ttnn.typecast(g, ttnn.float32) for _, g in gradients)
        norms = (ttnn.sum(ttnn.square(g), dim=[2, 3], keepdim=True) for g in float_gradients)
        total = next(norms)
        for norm in norms:
            total = ttnn.add(total, norm)
    scale = ttnn.clip(ttnn.rsqrt(ttnn.add(total, 1e-12)), 0.0, 1.0)
    if clip_value <= 0 and isinstance(optimizer, DeviceAdam) and optimizer.can_scale_in_step(gradients):
        optimizer.step(scale=scale)
    elif (os.environ.get("BLINKMIMIC_GROUPED_GRADIENT_SCALE", "0") == "1"
            and resident_grouped_pointwise.scale_gradients(gradients, scale, clip_value)):
        optimizer.step()
    elif (clip_value <= 0 and os.environ.get("BLINKMIMIC_DIRECT_GRADIENT_SCALE", "1") == "1"
            and all(g.dtype in (ttnn.bfloat16, ttnn.float32) for _, g in gradients)):
        for p, g in gradients:
            p.set_grad(ttnn.multiply(g, scale, dtype=g.dtype))
        optimizer.step()
    else:
        if float_gradients is None:
            float_gradients = (ttnn.typecast(g, ttnn.float32) for _, g in gradients)
        for (p, g), grad in zip(gradients, float_gradients, strict=True):
            grad = ttnn.multiply(grad, scale)
            if clip_value > 0:
                grad = ttnn.clip(grad, -clip_value, clip_value)
            p.set_grad(ttnn.typecast(grad, g.dtype))
        optimizer.step()
    if hasattr(optimizer, "finish"):
        optimizer.finish()
    value = detach(loss)
    d.context().reset_graph()
    return value


def world_update(world, optimizer, window, error_floor):
    first = window[0]
    state = unpack_state(first.state, world.joints)
    std = d.leaf(ttnn.maximum(d.raw(world.increment_norm.std()), d.raw(error_floor)))
    batch = first.state.shape()[2]
    direct_tape = (len(window) > 1 and batch % 32 == 0
                   and os.environ.get("BLINKMIMIC_WORLD_DENSE_TAPE", "1") == "1"
                   and d.raw(first.state).device().arch() == ttnn.Arch.BLACKHOLE)
    prepared = world.prepare(recurrent_rows=batch if direct_tape else None)
    if direct_tape:
        for layer in prepared[0]:
            if layer is not None:
                layer.allocate_sequence(batch, len(window))

    if len(window) > 1 and os.environ.get("BLINKMIMIC_BATCH_WORLD_LOSS", "0") == "1":
        predicted, actual, masks = [], [], []
        tape = StateTape.allocate(state, len(window), world.structured)
        keep = d.leaf(ttnn.ones_like(d.raw(first.alive)))
        for step, transition in enumerate(window):
            destinations = tape.views(step) if tape is not None else None
            state = world.step(state, transition.action, transition.xi_norm, prepared, tape_destinations=destinations,
                               step=step if direct_tape else None)
            predicted.append(state)
            actual.append(transition.next_state)
            masks.append(keep)
            keep = d.mul(keep, transition.alive)
        merged_predictions = tape.join(predicted) if tape is not None else join_rows(predicted)
        errors = state_error(merged_predictions, unpack_state(join_rows(actual), world.joints))
        # The baseline sums one mean per timestep before differentiation.
        keep = join_rows(masks)
        total = (resident_masked_loss.loss(errors, std, keep, len(window))
                 if os.environ.get("BLINKMIMIC_FUSED_WORLD_LOSS_ADJOINT", "1") == "1" else None)
        if total is None:
            total = d.mul(d.mean(d.mul(d.square(d.div(errors, std)), keep)), len(window))
    else:
        losses = []
        keep = None
        for step, transition in enumerate(window):
            state = world.step(state, transition.action, transition.xi_norm, prepared,
                               step=step if direct_tape else None)
            target = unpack_state(transition.next_state, world.joints)
            err = d.square(d.div(state_error(state, target), std))
            if keep is not None:
                err = d.mul(err, keep)
            losses.append(d.mean(err))
            keep = transition.alive if keep is None else d.mul(keep, transition.alive)
        total = losses[0]
        for loss in losses[1:]:
            total = d.add(total, loss)
    value = optimize(total, optimizer, world.net.parameters, deferred=prepared[0])
    return d.div(value, len(window))


def lambda_returns(values, rewards, survival, gamma, lam):
    target = values[-1]
    targets = []
    for i in reversed(range(len(rewards))):
        blended = d.add(d.mul(values[i + 1], 1 - lam), d.mul(target, lam))
        target = d.add(rewards[i], d.mul(d.mul(survival[i], blended), gamma))
        targets.append(target)
    return list(reversed(targets))


def join_rows(items):
    first = items[0]
    if isinstance(first, tuple):
        return tuple(join_rows(items_at_position) for items_at_position in zip(*items, strict=True))
    return d.cat(*items, dim=2)


def row_slices(value, batch, count):
    return d.split(value, *([batch] * count), dim=2)


def actor_critic_update(world, policy, critic, task, start, reference, policy_params, policy_opt, critic_opt,
                        horizon, gamma, lam, critic_epochs, clip_value, *, noise=True, update_critic_norm=True, noise_rng=None,
                        mark=None, critic_minibatches=1, normalize_critic_once=False, packed_history=False, stage_critic=None):
    state = unpack_state(start.state, world.joints)
    previous, history = start.previous, start.history
    batch = start.state.shape()[2]
    packed_ref = reference.window(start.frame, horizon)
    projected = reference.project_root_window(packed_ref, batch)
    first_ref = reference.unpack(d.take(packed_ref, 0, batch, dim=2),
                                 projected_root=reference.root_rows(projected, 0, batch))
    first_errors = task.position_errors(state, first_ref)
    direct_critic = os.environ.get("BLINKMIMIC_DIRECT_CRITIC_JOIN", "1") == "1"
    first = task.critic_input(state, first_ref, start.xi_norm, first_errors, split_fields=direct_critic)
    first = tuple(map(detach, first)) if direct_critic else detach(first)
    goals, rotations = (reference.policy_reference(packed_ref) if projected is None else (projected.goal, projected.r))
    goal_steps = row_slices(goals, batch, horizon + 1)
    rotation_steps = None
    if os.environ.get("BLINKMIMIC_FUSE_ROW_SPLITS") == "1":
        rotation_steps = tuple(zip(*(row_slices(value, batch, horizon + 1) for value in rotations), strict=True))
    states, actions, previous_actions = [], [], []
    prepare_inputs = os.environ.get("BLINKMIMIC_SCHEDULE_ACTOR_INPUTS") == "1"
    noise_values = None if noise_rng is None else d.leaf(noise_rng.uniform())
    noise_steps = None if noise_values is None or prepare_inputs else row_slices(noise_values, batch, horizon)
    if mark is not None:
        mark("reference_and_start_value")
    with frozen(world.net, critic.net):
        prepared_world = world.prepare(actor=True, recurrent_rows=batch)
        packed_history = (packed_history or batch <= 256) and batch % 32 == 0
        history_layout = (packed_history and policy.uses_native_history(batch)
                          and (os.environ.get("BLINKMIMIC_TILE_ALIGNED_HISTORY", "0") == "1"
                               or os.environ.get("BLINKMIMIC_ACTOR_HISTORY_READER", "0") == "1")
                          and policy.decoder.blocks[0][0].shape()[3] == 1022
                          and policy.decoder.blocks[0][0].shape()[2] % 32 == 0)
        prepared_decoder = policy.decoder.prepare(actor=True, history_layout=history_layout, recurrent_rows=batch)
        affine = policy.obs_norm.affine()
        direct_weight_tape = (packed_history and policy.uses_native_history(batch)
                              and os.environ.get("BLINKMIMIC_DECODER_WEIGHT_TAPE", "1") == "1")
        if direct_weight_tape:
            for i, layer in enumerate(prepared_decoder):
                layer.allocate_sequence(batch, horizon, decoder_scratch=i > 0)

        def normalize(obs):
            if (packed_history and policy.uses_native_history(obs.shape()[2])
                    and os.environ.get("BLINKMIMIC_AFFINE_PACK_BF16", "1") == "1"):
                return policy.obs_norm.normalize(obs, affine, output_dtype=ttnn.bfloat16)
            value = policy.obs_norm.normalize(obs, affine)
            return policy.pack_observation(value) if packed_history else value
        history = tuple(normalize(obs) for obs in history)
        actor_goals = d.take(goals, 0, batch * horizon, dim=2)
        latent = policy.encode(actor_goals)
        if (packed_history and policy.uses_native_history(batch)
                and os.environ.get("BLINKMIMIC_CAST_LATENT_BEFORE_SPLIT", "1") == "1"):
            latent = d.cast(latent, ttnn.bfloat16)
        latent_steps = row_slices(latent, batch, horizon)
        residuals = None
        offsets = None
        if prepare_inputs:
            if policy.ref_offset is not None:
                residuals = row_slices(policy.reference_action(actor_goals), batch, horizon)
            if noise_values is not None:
                normalized_noise = None
                if os.environ.get("BLINKMIMIC_FUSED_FEATURE_AFFINE", "1") == "1":
                    value = resident_affine.launch(d.raw(noise_values), d.raw(affine[0]), d.raw(affine[1]),
                                                   disturbance=d.raw(task.noise))
                    if value is not None:
                        normalized_noise = d.leaf(value)
                if normalized_noise is None:
                    noise_terms = d.mul(d.sub(d.mul(noise_values, 2), 1), task.noise)
                    normalized_noise = d.mul(d.sub(noise_terms, affine[0]), affine[1])
                offsets = row_slices(normalized_noise, batch, horizon)
        share_body_frame = os.environ.get("BLINKMIMIC_SHARE_BODY_FRAME") == "1"
        placed_observation = (offsets is not None and share_body_frame and batch >= 1024 and batch % 32 == 0
                              and os.environ.get("BLINKMIMIC_FUSED_ACTOR_OBSERVATION", "1") == "1"
                              and world.joints == 29 and d.raw(affine[1]).shape[3] == 99)
        direct_obs_bf16 = (packed_history and policy.uses_native_history(batch)
                           and os.environ.get("BLINKMIMIC_ACTOR_OBS_PACK_BF16", "1") == "1")
        if placed_observation:
            obs_constants = resident_actor_obs.constants(task.default_q, affine[1])
            obs_joint_offset = d.take(start.xi, 1, 30)
        obs_frame = None
        tape = StateTape.allocate(state, horizon, world.structured)
        action_tape = ActionTape.allocate(previous, horizon) if policy.ref_offset is not None else None
        for t in range(horizon):
            residual = None if residuals is None else residuals[t]
            action = policy.decode(history, goal_steps[t], latent_steps[t],
                                   prepared_decoder, packed_history, residual,
                                   step=t if direct_weight_tape else None,
                                   action_destination=action_tape.destination(t) if action_tape is not None else None)
            velocity = None if obs_frame is None else obs_frame[0]
            destinations = tape.views(t) if tape is not None else None
            state = world.step(state, action, start.xi_norm, prepared_world, velocity=velocity,
                               tape_destinations=destinations)
            states.append(state)
            actions.append(action)
            previous_actions.append(previous)
            if t + 1 < horizon:
                sample = noise if noise_steps is None else noise_steps[t]
                if rotation_steps is None:
                    rotation = tuple(d.take(component, (t + 1) * batch, (t + 2) * batch, dim=2)
                                     for component in rotations)
                else:
                    rotation = rotation_steps[t + 1]
                obs_frame = task.observation_frame(state, rotation) if share_body_frame else None
                if offsets is None:
                    obs = task.obs(state, action, start.xi, rotation, noise=sample, frame=obs_frame)
                    obs = normalize(obs)
                else:
                    obs = None
                    if placed_observation and obs_frame is not None:
                        fields = (state[4], state[5], obs_frame[0][1], *state[1][6:], action, obs_frame[1])
                        obs = resident_actor_obs.assemble(fields, obs_joint_offset, *obs_constants, offsets[t],
                                                          pack_bf16=direct_obs_bf16)
                    if obs is None:
                        raw_obs = task.obs(state, action, start.xi, rotation, noise=False, frame=obs_frame)
                        obs = d.mac(raw_obs, affine[1], offsets[t])
                    if packed_history:
                        obs = policy.pack_observation(obs)
                history = (*history[1:], obs)
            previous = action

        if mark is not None:
            mark("imagined_rollout")
        # Geometry and critic features share one time-by-batch grid.
        merged = tape.join(states) if tape is not None else join_rows(states)
        merged_ref = reference.unpack(
            d.take(packed_ref, batch, (horizon + 1) * batch, dim=2),
            packed_bodies=os.environ.get("BLINKMIMIC_PACKED_GEOMETRY") != "0",
            projected_root=reference.root_rows(projected, batch, (horizon + 1) * batch),
        )
        packed_errors = (os.environ.get("BLINKMIMIC_ACTOR_PACK_BODY_ERRORS") == "1" and batch % 32 == 0)
        windows = action_tape.windows(actions, previous_actions) if action_tape is not None else None
        merged_action, merged_previous = windows if windows is not None else (
            join_rows(actions), join_rows(previous_actions))
        body_errors, rewards = task.body_reward(merged, merged_ref, merged_action, merged_previous,
                                               keep_packed_errors=packed_errors)
        survival = task.survival(merged, merged_ref)
        # Only the terminal value contributes a critic-input gradient to SHAC.
        last_ref = reference.root_rows(projected, horizon * batch, (horizon + 1) * batch)
        if last_ref is None:
            last_ref = reference.root(d.take(packed_ref, horizon * batch, (horizon + 1) * batch, dim=2))
        last_errors = task.position_error_rows(body_errors, (horizon - 1) * batch, horizon * batch)
        bootstrap = critic(task.critic_input(states[-1], last_ref, start.xi_norm, last_errors))
        fuse_returns = os.environ.get("BLINKMIMIC_FUSE_RETURN_SCANS") == "1"
        if fuse_returns and return_scan.supported(rewards, survival, bootstrap, batch, horizon):
            objective = return_scan.actor_objective(rewards, survival, bootstrap, batch, horizon, gamma)
        else:
            reward_steps = row_slices(rewards, batch, horizon)
            survival_steps = row_slices(survival, batch, horizon)
            objective, mass = reward_steps[0], survival_steps[0]
            for t in range(1, horizon):
                objective = d.add(objective, d.mul(d.mul(mass, reward_steps[t]), gamma**t))
                mass = d.mul(mass, survival_steps[t])
            objective = d.add(objective, d.mul(d.mul(mass, bootstrap), gamma**horizon))
        if mark is not None:
            mark("rewards_and_bootstrap")
        actor_loss = optimize(d.mul(d.mean(objective), -1), policy_opt, policy_params, clip_value,
                              deferred=prepared_decoder, mark=mark)
        if mark is not None:
            mark("policy_optimizer")

    with no_grad():
        merged_xi = join_rows([start.xi_norm] * horizon)
        future = task.critic_input(merged, merged_ref, merged_xi, body_errors,
                                   pack_targets=True, split_fields=direct_critic)
        if direct_critic:
            from . import resident_feature_concat

            all_inputs = resident_feature_concat.join_row_groups((first, future))
        else:
            all_inputs = d.cat(first, future, dim=2)
        if update_critic_norm:
            critic.norm.update(all_inputs)
        critic_forward = critic
        if normalize_critic_once:
            # Keep the first projection's input format across all critic epochs.
            dtype = ttnn.bfloat16 if os.environ.get("BLINKMIMIC_ACTOR_CACHE_CRITIC_BF16") == "1" else ttnn.float32
            all_inputs = critic.norm.normalize(all_inputs, output_dtype=dtype)
            critic_forward = critic.net
        values = critic_forward(all_inputs)
        if fuse_returns and return_scan.supported(rewards, survival, values, batch, horizon, critic=True):
            target = return_scan.critic_targets(values, rewards, survival, batch, horizon, gamma, lam)
        else:
            v = row_slices(values, batch, horizon + 1)
            target = join_rows(lambda_returns(v, row_slices(detach(rewards), batch, horizon),
                                              row_slices(detach(survival), batch, horizon), gamma, lam))
        x = d.take(all_inputs, 0, horizon * batch, dim=2)
    if mark is not None:
        mark("critic_targets")
    if stage_critic is not None:
        stage_critic(x, target)
        return actor_loss, None
    critic_loss = fit_critic(critic, critic_forward, critic_opt, x, target, critic_epochs, critic_minibatches)
    if mark is not None:
        mark("critic_optimizer")
    return actor_loss, critic_loss


def fit_critic(critic, critic_forward, critic_opt, x, target, critic_epochs, critic_minibatches):
    with no_grad():
        if critic_minibatches == 1:
            batches = ((x, target),)
        else:
            rows = x.shape()[2] // critic_minibatches
            batches = tuple(zip(row_slices(x, rows, critic_minibatches),
                                row_slices(target, rows, critic_minibatches), strict=True))
    for _ in range(critic_epochs):
        for critic_input, critic_target in batches:
            prediction = critic_forward(critic_input)
            error = d.sub(prediction, critic_target)
            loss = critic_squared_error(error)
            critic_loss = optimize(loss, critic_opt, critic.net.parameters)
    return critic_loss


def critic_squared_error(error):
    value = d.raw(error)
    if (os.environ.get("BLINKMIMIC_FUSED_CRITIC_MSE_VJP", "1") != "1"
            or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
            or value.device().arch() != ttnn.Arch.BLACKHOLE
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or tuple(value.tile.tile_shape) != (32, 32)
            or value.tile.transpose_of_faces or value.tile.transpose_within_face):
        return d.mean(d.square(error))

    inverse = 1.0 / (error.shape()[2] * error.shape()[3])

    def forward(value):
        squared_sum = ttnn.sum(ttnn.square(value), dim=[2, 3], keepdim=True)
        return ttnn.multiply(squared_sum, inverse)

    def backward(gradient, _result, values, _active):
        # The original scalar multiplication runs at the seed gradient dtype,
        # before the sum adjoint broadcasts it into the FP32 error tensor.
        gradient = ttnn.typecast(ttnn.multiply(gradient, inverse), ttnn.float32)
        return (ttnn.multiply(gradient, values[0],
                              input_tensor_b_activations=[d.P(d.U.MUL_UNARY_SFPU, 2.0)]),)

    return d.op(forward, backward, error)
