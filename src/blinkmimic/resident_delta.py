"""Native G1 world-model output routing and its inverse gradient routing."""

import struct

import ttml
import ttnn

from . import resident_heading
from . import resident_ops as d


def supported(delta, *, native_bf16=False):
    return (delta.device().arch() == ttnn.Arch.BLACKHOLE
            and delta.shape[0] == delta.shape[1] == 1 and delta.shape[2] % 32 == 0
            and delta.shape[3] == 70 and delta.dtype == (ttnn.bfloat16 if native_bf16 else ttnn.float32)
            and delta.layout == ttnn.TILE_LAYOUT
            and delta.padded_shape == (1, 1, delta.shape[2], 96)
            and tuple(delta.tile.tile_shape) == (32, 32)
            and not delta.tile.transpose_of_faces and not delta.tile.transpose_within_face
            and delta.memory_config() == ttnn.DRAM_MEMORY_CONFIG)


def execute(inputs, rows, reverse=False, constants=(), destinations=(), *, affine=(), mixed=False):
    integrated = bool(constants)
    if reverse:
        widths = (70, 29) if integrated else (70,)
        io_pages = (14, 4 if integrated else 3)
    else:
        widths = (1,) * 12 + (29, 29)
        io_pages = (5 if integrated else 3, 14)
    shapes = tuple((1, 1, rows, width) for width in widths)
    mode = int(reverse) + 2 * int(integrated) + 4 * bool(affine) + 8 * mixed
    scratch = []
    if affine:
        scratch.append((1, 3 if reverse else 6))
    if affine and not reverse:
        scratch.append((8, 3))
    output_dtypes = None
    auxiliary = ()
    if mixed and reverse:
        output_dtypes = (ttnn.bfloat16, ttnn.float32) if integrated else (ttnn.bfloat16,)
        auxiliary = ((17, 3, ttnn.bfloat16),)
        io_pages = (io_pages[0], 1)
    elif mixed:
        auxiliary = ((2, 3, ttnn.bfloat16),)
        io_pages = (max(1, io_pages[0] - 3), io_pages[1])
    return resident_heading.run_tiles(
        (*inputs, *affine), len(shapes), "resident_delta_compute.cpp", (mode,), full_dest=True,
        split_rows=True, output_shapes=shapes, work_pages=rows // 32, core_data=constants,
        dataflow_kernel="resident_delta_dataflow.cpp", io_pages=io_pages, tail_outputs=destinations,
        dataflow_args=(mode,), scratch=scratch, output_dtypes=output_dtypes, auxiliary_buffers=auxiliary,
    )


def affine_supported(scale, offset):
    return all(not tensor.get_requires_grad() and raw.shape == (1, 1, 1, 70)
               and raw.dtype == ttnn.float32 and raw.layout == ttnn.TILE_LAYOUT
               and raw.memory_config() == ttnn.DRAM_MEMORY_CONFIG
               and raw.padded_shape == (1, 1, 32, 96)
               and tuple(raw.tile.tile_shape) == (32, 32) and not raw.tile.transpose_of_faces
               and not raw.tile.transpose_within_face
               for tensor, raw in ((tensor, d.raw(tensor)) for tensor in (scale, offset)))


def unpack(delta, joints=(), *, constants=(), destinations=(), affine=(), gradient_slot=None):
    if joints:
        a, b = constants
        constants = struct.unpack("<III", struct.pack("<fff", a, b, a + b))
    inputs = (delta, *joints)
    values = tuple(map(d.raw, inputs))
    rows = values[0].shape[2]
    scale_and_offset = tuple(map(d.raw, affine))
    mixed = values[0].dtype == ttnn.bfloat16
    outputs = execute(values, rows, constants=constants, destinations=destinations, affine=scale_and_offset, mixed=mixed)
    ctx = d.context()
    if not any(t.get_requires_grad() for t in inputs) or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return tuple(map(d.leaf, outputs))
    results = tuple(map(ttml.autograd.create_tensor, outputs))

    def backward():
        gradients = tuple(t.get_grad() if t.is_grad_initialized() else ttnn.zeros_like(y)
                          for t, y in zip(results, outputs, strict=True))
        gradients = tuple(ttnn.to_memory_config(g, ttnn.DRAM_MEMORY_CONFIG)
                          if g.memory_config() != ttnn.DRAM_MEMORY_CONFIG else g for g in gradients)
        packed_destinations = ()
        if gradient_slot is not None and mixed:
            packed_destinations = (gradient_slot, None) if joints else (gradient_slot,)
        packed = execute(gradients, rows, reverse=True, constants=constants, affine=scale_and_offset[:1],
                         mixed=mixed, destinations=packed_destinations)
        adjoints = (packed[0], gradients[12], packed[1]) if joints else packed
        for field, grad in zip(inputs, adjoints, strict=True):
            if field.get_requires_grad():
                field.add_grad(grad)

    node = ctx.add_backward_node(backward, ttml.autograd.get_links(inputs))
    for result in results:
        result.set_node(node)
    return results
