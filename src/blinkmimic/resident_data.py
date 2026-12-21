"""Ingress for MuJoCo transitions and device lookups into immutable reference data."""

import os
from pathlib import Path

import numpy as np
import ttnn

from . import resident_ops as d
from . import resident_column_split, resident_reference_body
from .resident_model import upload
from .resident_task import Reference


def indices(values):
    values = np.asarray(values, dtype=np.uint32)
    return ttnn.Tensor(values.tolist(), [1, values.size], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                       d.context().get_device())


def gather_rows(table, frame):
    """Copy only the selected aligned DRAM rows and tilize the resulting batch."""
    b, width = frame.shape[-1], table.shape[-1]
    device = table.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, b, width]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, b)
    args = ttnn.RuntimeArgs()
    offset = 0
    for group, size in ((large, high), (small, low)):
        for rng in group.ranges():
            for x in range(rng.start.x, rng.end.x + 1):
                for y in range(rng.start.y, rng.end.y + 1):
                    args[x][y] = [table.buffer_address(), frame.buffer_address(), out.buffer_address(), offset, size]
                    offset += size
    assert offset == b
    index_bytes, row_bytes = b * 4, width * 4
    burst = min(8, high)
    cbs = [
        ttnn.CBDescriptor(total_size=((size + 63) // 64) * 64, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                       page_size=((size + 63) // 64) * 64)])
        for index, (size, dtype) in enumerate((((high + 15) * 4, ttnn.uint32), (burst * row_bytes, ttnn.float32)))
    ]
    compile_args = [index_bytes, row_bytes, burst]
    for tensor in (table, frame, out):
        compile_args.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(Path(__file__).with_name("resident_reference_reader.cpp")),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores, compile_time_args=compile_args,
        runtime_args=args, config=ttnn.ReaderConfigDescriptor(),
    )
    ttnn.generic_op([table, frame, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
    return ttnn.to_layout(out, ttnn.TILE_LAYOUT)


class ReferenceBank:
    def __init__(self, motion, goal_frames, feet, contact_height=0.045):
        # This runs once when importing the motion library. Padding keeps each
        # embedding row aligned for the device reader.
        import torch

        goals = torch.cat([motion.goal(part, goal_frames)
                           for part in torch.arange(motion.num_frames).split(4096)])
        contact = getattr(motion, "ref_contact", None)
        if contact is None:
            contact = (motion.body_p[:, feet, 2] < contact_height).float()
        n = motion.num_frames
        self.joints = motion.q.shape[-1]
        self.goal_width, self.bodies, self.feet = goals.shape[-1], motion.body_p.shape[1], len(feet)
        body = torch.cat((motion.body_p, motion.body_R.flatten(-2), motion.body_v, motion.body_w), dim=-1)
        head = torch.cat((goals, motion.root_p, motion.root_R.flatten(-2), motion.q), dim=-1)
        self.native_bodies = (os.environ.get("BLINKMIMIC_REFERENCE_BODY_PACK", "l1") == "l1"
                              and d.context().get_device().arch() == ttnn.Arch.BLACKHOLE)
        if self.native_bodies:
            head = torch.nn.functional.pad(head, (0, (-head.shape[-1]) % 32))
            body = body.transpose(1, 2)
        self.body_begin = head.shape[-1]
        self.body_end = self.body_begin + 18 * self.bodies
        packed = torch.cat((head, body.reshape(n, -1), contact), dim=-1)
        pad = (-packed.shape[-1]) % 32
        if pad:
            packed = torch.nn.functional.pad(packed, (0, pad))
        self.table = ttnn.to_layout(d.raw(upload(packed)), ttnn.ROW_MAJOR_LAYOUT)

    def rows(self, frame, offset=0):
        frame, end = frame
        if offset:
            frame = ttnn.minimum(ttnn.add(frame, offset), end)
        return d.leaf(gather_rows(self.table, frame))

    def goal(self, frame):
        return d.take(self.rows(frame), 0, self.goal_width)

    def __call__(self, frame, offset):
        return self.unpack(self.rows(frame, offset))

    def window(self, frame_and_end, horizon):
        frame, end = frame_and_end
        ids = [frame]
        ids.extend(ttnn.minimum(ttnn.add(frame, offset), end) for offset in range(1, horizon + 1))
        return d.leaf(gather_rows(self.table, ttnn.concat(ids, dim=1)))

    def policy_reference(self, packed):
        goal = d.take(packed, 0, self.goal_width)
        rot = d.take(packed, self.goal_width + 3, self.goal_width + 12)
        return goal, d.components(rot)

    def root(self, packed):
        start = self.goal_width
        goal, p, rot, q = (d.take(packed, lo, hi) for lo, hi in (
            (0, start), (start, start + 3), (start + 3, start + 12), (start + 12, start + 12 + self.joints)))
        return Reference(p, d.components(rot), q, (), goal, ())

    def project_root_window(self, packed, batch):
        """Read each immutable reference field once for the whole rollout."""
        value = d.raw(packed)
        if (os.environ.get("BLINKMIMIC_REFERENCE_ROOT_WINDOW", "1") != "1"
                or value.device().arch() != ttnn.Arch.BLACKHOLE or batch % 32
                or value.shape[2] % batch or not 0 < self.joints <= 32
                or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
                or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                or not d.can_narrow(value, 2, batch, 2 * batch)):
            return None
        # Read only the tiles that contain the root fields, using the
        # original table's row stride.
        first, offset = divmod(self.goal_width, 32)
        count = (offset + 12 + self.joints + 31) // 32
        ranges = ((offset, 3), *((offset + 3 + i, 1) for i in range(9)), (offset + 12, self.joints))
        parts = tuple(map(d.leaf, resident_column_split.project(value, first, count, ranges)))
        contacts = ()
        if self.feet:
            first, offset = divmod(self.body_end, 32)
            ranges = tuple((offset + i, 1) for i in range(self.feet))
            count = (offset + self.feet + 31) // 32
            contacts = tuple(map(d.leaf, resident_column_split.project(value, first, count, ranges)))
        goal = d.take(packed, 0, self.goal_width)
        return Reference(parts[0], parts[1:10], parts[10], (), goal, contacts)

    @staticmethod
    def root_rows(root, start, end):
        if root is None:
            return None

        def take(field):
            return d.take(field, start, end, dim=2)

        return Reference(take(root.p), tuple(map(take, root.r)), take(root.q), (),
                         take(root.goal), tuple(map(take, root.contact)))

    def unpack(self, packed, *, packed_bodies=False, projected_root=None):
        root = self.root(packed) if projected_root is None else projected_root
        value = d.raw(packed)
        rows = value.shape[2]
        if (self.native_bodies and packed_bodies and rows % 1024 == 0
                and (rows // 1024 * self.bodies) % d.dram_banks(value.device()) == 0):
            geometry = resident_reference_body.pack(value, self.body_begin, self.bodies)
            planes = tuple(d.leaf(ttnn.narrow(geometry, 0, index, 1)) for index in range(18))
            bodies = planes[:3], planes[3:12], planes[12:15], planes[15:]
            native = True
        else:
            data = d.take(packed, self.body_begin, self.body_end)
            if self.native_bodies:
                compact = ttnn.untilize(d.raw(data))
                body_major = ttnn.permute(ttnn.reshape(compact, (1, rows, 18, self.bodies)), (0, 3, 1, 2))
                grouped = d.leaf(ttnn.to_layout(body_major, ttnn.TILE_LAYOUT))
            else:
                grouped = d.unflatten_bodies(data, self.bodies)
            bodies = d.split(grouped, 3, 9, 3, 3)
            native = False
        contact = (projected_root.contact if projected_root is not None else
                   tuple(d.take(packed, self.body_end + i, self.body_end + i + 1) for i in range(self.feet)))
        return Reference(root.p, root.r, root.q, bodies, root.goal, contact, packed_bodies=native)
