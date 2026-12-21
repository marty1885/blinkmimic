"""Write recurrent outputs directly to aligned horizon storage."""

import os

import ttnn

from . import resident_ops as d


class StateTape:
    def __init__(self, fields, steps, include_motion):
        self.batch = fields[0].shape[2]
        self.include_motion = include_motion
        shapes = [tuple(field.shape) for field in fields]
        if include_motion:
            shapes.extend([shapes[0]] * 9)
            fields = (*fields, *([fields[0]] * 9))
        self.roots = tuple(ttnn.empty((dims[0], dims[1], dims[2] * steps, dims[3]),
                                      dtype=field.dtype, layout=field.layout, device=field.device(),
                                      memory_config=field.memory_config())
                           for dims, field in zip(shapes, fields, strict=True))
        self.pieces = []

    @classmethod
    def allocate(cls, state, steps, structured):
        if (not structured or os.environ.get("BLINKMIMIC_DIRECT_STATE_TAPE") != "1"
                or os.environ.get("BLINKMIMIC_FUSE_MOTION_STEP") != "1"):
            return None
        fields = tuple(map(d.raw, (*state[1], state[4], state[5])))
        batch = fields[0].shape[2]
        if not all(d.can_narrow(field, 2, batch, 2 * batch) for field in fields):
            return None
        return cls(fields, steps, os.environ.get("BLINKMIMIC_SCALAR_STATE_TAPE") == "1")

    def views(self, step):
        outputs = tuple(ttnn.narrow(root, 2, step * self.batch, self.batch) for root in self.roots)
        self.pieces.append(outputs)
        return outputs[:9], outputs[9:11], outputs[11:]

    def join(self, states):
        p, r, v, w, q, qd = zip(*states, strict=True)
        fields = (*zip(*r, strict=True), q, qd)
        if self.include_motion:
            for series in (v, w, p):
                planes = tuple(value if isinstance(value, tuple) else d.components(value) for value in series)
                fields += tuple(zip(*planes, strict=True))
        merged = []
        for index, (root, series) in enumerate(zip(self.roots, fields, strict=True)):
            # Fall back to a materialized concat if a timestep used the generic integrator.
            valid = all(d.raw(value).buffer_address() == views[index].buffer_address()
                        for value, views in zip(series, self.pieces, strict=True))
            merged.append(d.cat(*series, dim=2, alias=root if valid else None))
        if self.include_motion:
            velocity, angular, position = (d.cat(*merged[start:start+3]) for start in (11, 14, 17))
        else:
            position, velocity, angular = (d.cat(*series, dim=2) for series in (p, v, w))
        return position, tuple(merged[:9]), velocity, angular, merged[9], merged[10]


class ActionTape:
    """Share the current and previous action windows through one tile-aligned buffer."""

    def __init__(self, value, steps):
        self.batch = value.shape[2]
        self.steps = steps
        self.storage = ttnn.empty((1, 1, self.batch * (steps + 1), value.shape[3]),
                                  dtype=value.dtype, layout=value.layout, device=value.device(),
                                  memory_config=value.memory_config())
        ttnn.copy(value, ttnn.narrow(self.storage, 2, 0, self.batch))

    @classmethod
    def allocate(cls, previous, steps):
        if os.environ.get("BLINKMIMIC_ACTION_TAPE", "1") != "1":
            return None
        value = d.raw(previous)
        batch = value.shape[2]
        if value.dtype != ttnn.float32 or not d.can_narrow(value, 2, batch, 2 * batch):
            return None
        return cls(value, steps)

    def destination(self, step):
        return ttnn.narrow(self.storage, 2, (step + 1) * self.batch, self.batch)

    def windows(self, actions, previous):
        if not all(d.raw(action).buffer_address() == self.destination(step).buffer_address()
                   for step, action in enumerate(actions)):
            return None
        rows = self.steps * self.batch
        current_view = ttnn.narrow(self.storage, 2, self.batch, rows)
        previous_view = ttnn.narrow(self.storage, 2, 0, rows)
        # Separate autograd edges preserve the accumulation order used by the two joins.
        return d.cat(*actions, dim=2, alias=current_view), d.cat(*previous, dim=2, alias=previous_view)
