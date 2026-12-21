"""Assemble the G1 decoder history directly in BF16 tiles."""

import os
from pathlib import Path

import ttnn

from . import resident_ops as d

WIDTHS = (32,) + (99,) * 10
PACKED = sum(WIDTHS)


def column_permutation():
    return (tuple(range(32))
            + tuple(32 + i * 99 + col for i in range(10) for col in range(96))
            + tuple(32 + i * 99 + col for i in range(10) for col in range(96, 99)))


def run(inputs, reverse=False, destination=None, *, tile_aligned=False, tail_only=False):
    value = inputs[0]
    rows, device = value.shape[2], value.device()
    widths = WIDTHS if reverse else (30 if tail_only else PACKED,)
    outputs = ((destination,) if destination is not None else
               tuple(ttnn.empty((1, 1, rows, width), dtype=value.dtype, layout=value.layout,
                                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for width in widths))
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    work = rows // 16
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, work)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    source = [tensor.buffer_address() for tensor in inputs]
    dest = [tensor.buffer_address() for tensor in outputs]
    start = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [start, count, *source, *(dest if tile_aligned else ())]
                    compute[x][y] = [count]
                    writer[x][y] = [start, count, *dest]
                    start += count
    assert start == work

    mode = int(reverse)
    fp32 = value.dtype == ttnn.float32
    tile_bytes = 4096 if fp32 else 2048
    kernel = "resident_history_layout" if tile_aligned else "resident_history"
    flow = str(Path(__file__).with_name(kernel + "_dataflow.cpp"))
    math = str(Path(__file__).with_name(kernel + "_compute.cpp"))
    file_path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    config = ttnn.ComputeConfigDescriptor(dst_full_sync_en=True, fp32_dest_acc_en=fp32)
    if fp32:
        config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernel_args = [mode, int(fp32)] + ([int(tail_only)] if tile_aligned else [])
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=file_path, core_ranges=cores,
                              compile_time_args=[*kernel_args, *ttnn.TensorAccessorArgs(value).get_compile_time_args()],
                              runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=file_path, core_ranges=cores,
                              compile_time_args=kernel_args, runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=file_path, core_ranges=cores,
                              compile_time_args=[*kernel_args, *ttnn.TensorAccessorArgs(outputs[0]).get_compile_time_args()],
                              runtime_args=writer, defines=[("HISTORY_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    if tile_aligned:
        in_pages, out_pages = (1, 10) if reverse else (10, 1)
    else:
        in_pages, out_pages = (32, 41) if reverse else (41, 32)
    cb_pages = ((0, in_pages), (16, out_pages)) + (((8, 8),) if tile_aligned and not tail_only else ())
    buffers = [
        ttnn.CBDescriptor(total_size=2 * pages * tile_bytes, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=value.dtype, page_size=tile_bytes)])
        for index, pages in cb_pages
    ]
    ttnn.generic_op([*inputs, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return outputs


def remap_weight(value, *, to_aligned):
    fields = run((value,), reverse=True, tile_aligned=not to_aligned)
    return run(fields, tile_aligned=to_aligned)[0]


def assemble(tensors, destination=None, *, tile_aligned=False, defer_forward=False):
    def forward(*values):
        return destination if defer_forward else run(values, destination=destination, tile_aligned=tile_aligned)[0]

    def backward(grad, _output, _values, active):
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        if grad.dtype != ttnn.bfloat16:
            grad = ttnn.typecast(grad, ttnn.bfloat16)
        return tuple(g if needed else None for g, needed in zip(run((grad,), reverse=True, tile_aligned=tile_aligned), active, strict=True))

    return d.op(forward, backward, *tensors)



def deferred_projection(tensors, layer, following, step):
    if os.environ.get("BLINKMIMIC_ACTOR_HISTORY_READER", "0") != "1":
        return None
    try:
        from ._blinkmimic_norm import actor_history_projection
    except ImportError:
        return None

    tape, target = layer.input_slot(step), following.input_slot(step)
    values = tuple(map(d.raw, tensors))
    if (not layer.history_layout or following.decoder_input_grad is None or layer.activation is None
            or tape is None or target is None or layer.w.dtype != ttnn.bfloat8_b
            or tuple(layer.w.shape) != (1, 1, 2048, 1022)
            or tuple(tape.shape) != (1, 1, 1280, 1022)
            or tuple(target.shape) != (1, 1, 1280, 2048) or target.dtype != ttnn.bfloat8_b
            or any(tuple(v.shape) != (1, 1, 1280, width) or v.dtype != ttnn.bfloat16
                   or v.layout != ttnn.TILE_LAYOUT or v.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   or tuple(v.tile.tile_shape) != (32, 32) or v.tile.transpose_within_face
                   or v.tile.transpose_of_faces
                   for v, width in zip(values, WIDTHS, strict=True))):
        return None

    plan = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(8, 10),
        in0_block_w=4, out_block_h=4, out_block_w=8,
        out_subblock_h=2, out_subblock_w=2, per_core_M=4, per_core_N=8,
        transpose_mcast=False, fused_activation=layer.activation, fuse_batch=True,
    )
    tail, = run(values, tile_aligned=True, tail_only=True)

    def project(value):
        return actor_history_projection([*values, tail], value, layer.w, layer.b, target, plan, layer.compute_config)

    return assemble(tensors, destination=tape, tile_aligned=True, defer_forward=True), project
