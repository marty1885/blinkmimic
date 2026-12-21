"""Fuse the frozen world model's recurrent LayerNorm and SiLU on Blackhole."""

import os
from pathlib import Path

import ttml
import ttnn

from . import resident_ops as d


def supported(value):
    return (value.device().arch() == ttnn.Arch.BLACKHOLE
            and tuple(value.shape) in ((1, 1, 1024, 1024), (1, 1, 1280, 1024))
            and value.dtype == ttnn.bfloat16 and value.layout == ttnn.TILE_LAYOUT
            and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG)


def constants(device):
    args = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    return ttnn.full((1, 1, 32, 32), 1 / 1024, **args)


def pair_launch(value, inputs, *, reverse=False, destination=None, output_dtype=ttnn.bfloat16):
    device = value.device()
    rows = value.shape[2]
    count = rows // 16
    grid = device.compute_with_storage_grid_size()
    logical = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in logical])
    stats = (1, 1, rows, 1)
    shapes = (value.shape,) if reverse else (value.shape, value.shape, stats, stats)
    outputs = tuple(destination if i == 0 and destination is not None else
                    ttnn.empty(shape, device=device, dtype=output_dtype if i == 0 else value.dtype, layout=value.layout)
                    for i, shape in enumerate(shapes))
    reader, writer = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    addresses = [tensor.buffer_address() for tensor in inputs]
    destinations = [tensor.buffer_address() for tensor in outputs]
    for i, core in enumerate(logical):
        peer = device.worker_core_from_logical_core(logical[i ^ 1])
        reader[core.x][core.y] = [i, *addresses]
        writer[core.x][core.y] = [i, *destinations, peer.x, peer.y]
    flow = str(Path(__file__).with_name("resident_norm_silu_pair_dataflow.cpp"))
    kernel = "resident_norm_silu_pair.cpp" if reverse else "resident_norm_silu_pair_fw.cpp"
    compute = str(Path(__file__).with_name(kernel))
    source_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = ttnn.TensorAccessorArgs(value).get_compile_time_args()
    defines = [("NORM_REVERSE", "1")] if reverse else []
    if os.environ.get("BLINKMIMIC_RECURRENT_NORM_SHORT_AFFINE", "0") == "1":
        defines.append(("SHORT_AFFINE_READS", "1"))
    pack_bfp8 = output_dtype == ttnn.bfloat8_b
    if pack_bfp8:
        defines.append(("PACK_BFP8_OUTPUT", "1"))
    pipelined = reverse and os.environ.get("BLINKMIMIC_RECURRENT_NORM_PIPELINED", "0") == "1"
    compute_defines = [("PIPELINE_NORM_INPUT", "1")] if pipelined else []
    defines.extend(compute_defines)
    flow_args = [*args, *ttnn.TensorAccessorArgs(outputs[0]).get_compile_time_args()]
    if reverse:
        flow_args.extend(ttnn.TensorAccessorArgs(inputs[2]).get_compile_time_args())
    cfg = ttnn.ComputeConfigDescriptor(
        fp32_dest_acc_en=True, dst_full_sync_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source_type, core_ranges=cores,
                              compile_time_args=flow_args, runtime_args=reader, defines=defines, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=compute, source_type=source_type, core_ranges=cores, config=cfg, defines=compute_defines),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source_type, core_ranges=cores,
                              compile_time_args=flow_args,
                              runtime_args=writer, config=ttnn.WriterConfigDescriptor(),
                              defines=[*defines, ("NORM_WRITER", "1")]),
    ]
    bf16 = {0: 1, 2: 16, 4: 1, 6: 16, 7: 1, 9: 16, 17: 16}
    fp32 = {13: 2, 14: 2, 15: 2}
    if reverse:
        bf16.update({12: 2, 18: 16})
        fp32.update({10: 16, 11: 16})
    else:
        bf16.update({3: 16, 11: 4, 12: 4})
    buffers = []
    bfp8 = {9: bf16.pop(9)} if pack_bfp8 else {}
    for dtype, size, caps in ((ttnn.bfloat16, 2048, bf16), (ttnn.float32, 4096, fp32),
                             (ttnn.bfloat8_b, 1088, bfp8)):
        for index, pages in caps.items():
            buffers.append(ttnn.CBDescriptor(
                total_size=pages * size, core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)]))
    semaphores = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)]
    ttnn.generic_op([*inputs, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=buffers))
    return outputs


def apply(tensor, gamma, beta, scale, scratch=None, activation_dtype=ttnn.bfloat16,
          adjoint_dtype=ttnn.bfloat16):
    x, g, b = map(d.raw, (tensor, gamma, beta))
    if (not supported(x) or any(p.get_requires_grad() for p in (gamma, beta))
            or any(tuple(p.shape) != (1, 1, 1, 1024) or p.dtype != x.dtype
                   or p.layout != x.layout or p.memory_config() != x.memory_config() for p in (g, b))):
        return None
    activated, preact, mean, rstd = pair_launch(
        x, (scale, g, b, x), destination=scratch, output_dtype=activation_dtype,
    )
    ctx = d.context()
    if not tensor.get_requires_grad() or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return d.leaf(activated)
    result = ttml.autograd.create_tensor(activated)

    def backward():
        incoming = result.get_grad()
        if incoming.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
            incoming = ttnn.to_memory_config(incoming, x.memory_config())
        if incoming.dtype != x.dtype:
            incoming = ttnn.typecast(incoming, x.dtype)
        destination = scratch if scratch is not None and scratch.dtype == adjoint_dtype else None
        grad, = pair_launch(x, (scale, preact, incoming, g, rstd, mean, x), reverse=True,
                            destination=destination, output_dtype=adjoint_dtype)
        tensor.add_grad(grad)

    result.set_node(ctx.add_backward_node(backward, ttml.autograd.get_links((tensor,))))
    return result
