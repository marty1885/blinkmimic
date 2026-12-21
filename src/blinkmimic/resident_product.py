"""Fused small products on tiles holding one component per environment."""

from collections import Counter
import os
from pathlib import Path

import ttml
import ttnn

from . import resident_ops as d


def transpose(tensors, rows, cols):
    return tuple(tensors[i * cols + j] for j in range(cols) for i in range(rows))


def supported(inputs):
    first = inputs[0].shape()
    if first[-1] not in (1, 32) or any(x.shape() != first for x in inputs):
        return False
    return all(value.dtype == ttnn.float32 and value.layout == ttnn.TILE_LAYOUT and not value.is_sharded()
               for value in map(d.raw, inputs))


def run(a, b, m, k, n, use_l1=False, previous=(), *, share_left=False):
    values = (*a, *b)
    dtype = ttnn.float32
    device = values[0].device()
    shape = values[0].shape
    # Only recurrent per-step tensors fit here. The batched FK tape and the
    # concatenated horizon use DRAM.
    small = shape[0] == shape[1] == 1 and shape[2] <= 256
    memory = ttnn.L1_MEMORY_CONFIG if use_l1 and small else ttnn.DRAM_MEMORY_CONFIG
    outputs = tuple(ttnn.empty(shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device,
                               memory_config=memory) for _ in range(m * n))
    n_tiles = shape[0] * shape[1] * ((shape[2] + 31) // 32) * ((shape[3] + 31) // 32)
    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    # With enough independent tiles, reuse both operands from each core's CB.
    # The per-output path keeps more cores busy in short recurrent steps.
    reuse_factor = int(os.environ.get("BLINKMIMIC_PRODUCT_REUSE_GRID_DIVISOR", "1"))
    reuse = n_tiles * reuse_factor >= grid.x * grid.y and (min(m, n) > 1 or share_left)
    schedule = 1 if reuse else 0
    if (os.environ.get("BLINKMIMIC_PRODUCT_ROW_SCHEDULE") == "1" and not reuse
            and m > 1 and n > 1 and n_tiles * m >= grid.x * grid.y):
        schedule = 2
    cells = {0: 1, 1: m * n, 2: n}[schedule]
    previous_mask = sum(1 << index for index, value in enumerate(previous) if value is not None)
    accumulate = bool(previous_mask)
    input_tiles = {0: 2 * k, 1: m * k + k * n, 2: k + k * n}[schedule] + (cells if accumulate else 0)
    work = n_tiles * m * n // cells
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, work)
    reader, compute, writer = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    src = [value.buffer_address() for value in values]
    if accumulate:
        src.extend((previous_mask, *(value.buffer_address() if value is not None else 0 for value in previous)))
    dest = [value.buffer_address() for value in outputs]
    offset = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [offset, count, *src]
                    writer[x][y] = [offset, count, *dest]
                    compute[x][y] = [count, offset, previous_mask]
                    offset += count
    assert offset == work
    dataflow = str(Path(__file__).with_name("resident_product_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_product_compute.cpp"))
    all_tensors = (*values, *outputs)
    is_l1 = [tensor.memory_config().buffer_type == ttnn.BufferType.L1 for tensor in all_tensors]
    mask = sum(flag << i for i, flag in enumerate(is_l1))
    dram = next((t for t, flag in zip(all_tensors, is_l1, strict=True) if not flag), values[0])
    l1 = next((t for t, flag in zip(all_tensors, is_l1, strict=True) if flag), values[0])
    args = [m, k, n, mask & 0xffffffff, mask >> 32, schedule, int(accumulate), *ttnn.TensorAccessorArgs(dram).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(l1).get_compile_time_args()]
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    kernels = [
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=source, core_ranges=cores, compile_time_args=args,
                              runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores, compile_time_args=[m, k, n, schedule, int(accumulate)],
                              runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=source, core_ranges=cores, compile_time_args=args,
                              runtime_args=writer, defines=[("PRODUCT_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    cbs = [
        ttnn.CBDescriptor(total_size=4096 * tiles, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                       page_size=4096)])
        for index, tiles in ((0, 2 * input_tiles), (16, 2 * cells))
    ]
    ttnn.generic_op([*values, *(v for v in previous if v is not None), *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return outputs


def product_adjoint(targets, left, right, m, k, n):
    previous = []
    if (os.environ.get("BLINKMIMIC_FUSED_PRODUCT_ACCUMULATION", "1") == "1" and len(targets) <= 32
            and left[0].device().arch() == ttnn.Arch.BLACKHOLE):
        counts = Counter(map(id, targets))
        for x in targets:
            grad = (x.get_grad() if x.get_requires_grad() and x.is_grad_initialized()
                    and counts[id(x)] == 1 else None)
            if grad is not None and (grad.shape != left[0].shape or grad.padded_shape != left[0].padded_shape
                                     or grad.dtype != ttnn.float32
                                     or grad.layout != ttnn.TILE_LAYOUT
                                     or grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG):
                grad = None
            previous.append(grad)
    values = run(left, right, m, k, n, previous=previous)
    for index, (x, grad) in enumerate(zip(targets, values, strict=True)):
        if x.get_requires_grad():
            if previous and previous[index] is not None:
                x.set_grad(grad)
            else:
                x.add_grad(grad)


def product(a, b, m, k, n):
    lhs, rhs = tuple(map(d.raw, a)), tuple(map(d.raw, b))
    values = run(lhs, rhs, m, k, n)
    ctx = d.context()
    ga = any(x.get_requires_grad() for x in a)
    gb = any(x.get_requires_grad() for x in b)
    if not (ga or gb) or ctx.get_gradient_mode() != ttml.autograd.GradMode.ENABLED:
        return tuple(map(d.leaf, values))
    outputs = tuple(ttml.autograd.create_tensor(value) for value in values)

    def backward():
        gradient = tuple(
            output.get_grad() if output.is_grad_initialized() else ttnn.zeros_like(value)
            for output, value in zip(outputs, values, strict=True)
        )
        if ga:
            product_adjoint(a, gradient, transpose(rhs, k, n), m, n, k)
        if gb:
            # A reference column of a grouped product is constant across the
            # imagined step. Drop its input VJP columns before scheduling.
            live_cols = [j for j in range(n) if any(b[i * n + j].get_requires_grad() for i in range(k))]
            selected = tuple(gradient[i * n + j] for i in range(m) for j in live_cols)
            targets = tuple(b[i * n + j] for i in range(k) for j in live_cols)
            product_adjoint(targets, transpose(lhs, m, k), selected, k, m, len(live_cols))

    node = ctx.add_backward_node(backward, ttml.autograd.get_links((*a, *b)))
    for output in outputs:
        output.set_node(node)
    return outputs


def matvec(matrix, vector):
    def columns(value):
        return tuple(d.raw_slice(value, i, i + 1, 3) for i in range(3))

    def packed(values):
        return ttnn.concat(values, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def forward(*values):
        return packed(run(values[:-1], columns(values[-1]), 3, 3, 1, use_l1=True))

    def backward(grad, result, values, active):
        matrix, vector = values[:-1], values[-1]
        g = columns(grad)
        # The three partials feed concat immediately. Nothing kept for the
        # recurrent tape or TTML gradient accumulator occupies L1 here.
        dm = run(g, columns(vector), 3, 1, 3) if any(active[:-1]) else (None,) * 9
        dv = packed(run(transpose(matrix, 3, 3), g, 3, 3, 1, use_l1=True)) if active[-1] else None
        return (*dm, dv)

    return d.op(forward, backward, *matrix, vector)
