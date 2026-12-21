"""Trainable world-model SiLU and LayerNorm backward on Blackhole."""

from pathlib import Path

import ttnn


def supported(activation):
    return (
        tuple(activation.shape) == (1, 1, 2048, 1024)
        and activation.device().arch() == ttnn.Arch.BLACKHOLE
        and activation.dtype == ttnn.bfloat16
        and activation.layout == ttnn.TILE_LAYOUT
        and activation.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    )


def launch(value, weight, mean, rstd, preactivation, upstream, destination):
    rows = value.shape[2] // 32
    device = value.device()
    partials = ttnn.empty((1, 2, rows, 1024), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    grid = device.compute_with_storage_grid_size()
    coords = [ttnn.CoreCoord(row // grid.y, row % grid.y) for row in range(rows)]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in coords])
    read_args, write_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    inputs = (value, weight, mean, rstd, preactivation, upstream)
    outputs = (destination, partials)
    for row, core in enumerate(coords):
        read_args[core.x][core.y] = [row, *(tensor.buffer_address() for tensor in inputs)]
        write_args[core.x][core.y] = [row, *(tensor.buffer_address() for tensor in outputs)]

    prefix = Path(__file__).with_name("resident_silu_layernorm_backward")
    flow = str(prefix) + "_dataflow.cpp"
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    def compile_args(tensors):
        return [arg for tensor in tensors for arg in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]

    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=compile_args(inputs), runtime_args=read_args,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(prefix) + "_compute.cpp", source_type=source, core_ranges=cores,
                              compile_time_args=[1, 3, 0, 32],
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                  fp32_dest_acc_en=True)),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=[rows, *compile_args(outputs)],
                              runtime_args=write_args, defines=[("WRITE_GRADIENTS", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    bf16 = ((0, 1), (2, 32), (3, 33), (4, 1), (5, 32), (6, 32), (7, 1), (8, 1), (9, 6),
            (10, 3), (12, 1), (17, 8), (18, 8))
    bf16 += ((21, 1),)
    fp32 = ((13, 1), (14, 1), (19, 6), (20, 6))
    buffers = [
        ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                     page_size=size)])
        for dtype, size, group in ((ttnn.bfloat16, 2048, bf16), (ttnn.float32, 4096, fp32))
        for index, pages in group
    ]
    ttnn.generic_op([*inputs, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    summed = ttnn.sum(partials, dim=2, keepdim=True)
    parameter_grads = ttnn.typecast(summed, ttnn.bfloat16)
    return destination, ttnn.narrow(parameter_grads, 1, 0, 1), ttnn.narrow(parameter_grads, 1, 1, 1)


def apply(x, weight, bias, gradient_slot, activation_slot):
    from . import resident_ops as d

    if not supported(d.raw(x)) or not all(t.get_requires_grad() for t in (x, weight, bias)):
        return None
    try:
        from ._blinkmimic_norm import forward
    except ImportError:
        return None

    preactivation, mean, rstd = forward(d.raw(x), d.raw(weight), d.raw(bias), 1e-5)

    def backward(upstream, _output, inputs, _active):
        return launch(inputs[0], inputs[1], mean, rstd, preactivation, upstream, gradient_slot)

    return d.op(lambda *_: ttnn.silu(preactivation, output_tensor=activation_slot), backward, x, weight, bias)
