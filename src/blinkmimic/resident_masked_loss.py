"""World-model masked squared error with a direct adjoint."""

from pathlib import Path

import ttml
import ttnn

from . import resident_ops as d


def launch(errors, mask, inverse, upstream=None):
    device = errors.device()
    rows, width = errors.shape[2], errors.shape[3]
    columns = (width + 31) // 32
    reverse = upstream is not None
    inputs = (errors, mask, inverse, upstream) if reverse else (errors, mask, inverse)
    value = ttnn.empty(errors.shape, device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    pages = rows // 32 * columns
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, pages)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    address = [x.buffer_address() for x in inputs]
    first = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [first, count, *address]
                    compute[x][y] = [first, count]
                    writer[x][y] = [first, count, value.buffer_address()]
                    first += count
    assert first == pages
    flow = str(Path(__file__).with_name("resident_masked_loss_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_masked_loss_compute.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = [int(reverse), columns]
    flow_args = [*args, *ttnn.TensorAccessorArgs(errors).get_compile_time_args()]
    cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores, compile_time_args=flow_args,
                              runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores, compile_time_args=args,
                              runtime_args=compute, config=cfg),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores, compile_time_args=flow_args,
                              runtime_args=writer, defines=[("MASKED_LOSS_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    capacities = [(0, 8), (1, 8), (2, columns), (16, 8)]
    if reverse:
        capacities.append((3, 1))
    buffers = [
        ttnn.CBDescriptor(total_size=count * 4096, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)])
        for index, count in capacities
    ]
    ttnn.generic_op([*inputs, value], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=[]))
    return value


def loss(errors, std, mask, window):
    if std.get_requires_grad() or mask.get_requires_grad():
        return None
    value, deviation, keep = map(d.raw, (errors, std, mask))
    rows, width = value.shape[2], value.shape[3]
    padded_width = ((width + 31) // 32) * 32
    if (value.device().arch() != ttnn.Arch.BLACKHOLE or rows < 1024 or rows % 32
            or tuple(value.shape) != (1, 1, rows, width) or not 32 <= width <= 128
            or tuple(keep.shape) != (1, 1, rows, 1) or tuple(deviation.shape) != (1, 1, 1, width)
            or tuple(value.padded_shape) != (1, 1, rows, padded_width)
            or tuple(keep.padded_shape) != (1, 1, rows, 32)
            or tuple(deviation.padded_shape) != (1, 1, 32, padded_width)
            or any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT
                   or tuple(t.tile.tile_shape) != (32, 32) or t.tile.transpose_of_faces
                   or t.tile.transpose_within_face or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                   for t in (value, deviation, keep))):
        return None
    inverse = ttnn.reciprocal(deviation)
    mean_scale = 1.0 / (rows * width)

    def forward(x):
        weighted = launch(x, keep, inverse)
        return ttnn.multiply(ttnn.multiply(ttnn.sum(weighted, dim=[2, 3], keepdim=True), mean_scale), float(window))

    def backward(grad, _output, inputs, _active):
        upstream = ttnn.multiply(ttnn.multiply(grad, float(window)), mean_scale)
        # The scalar is promoted when the reference broadcasts it over
        # the FP32 error tensor. Preserve its scalar rounding first.
        if upstream.dtype != ttnn.float32:
            upstream = ttnn.typecast(upstream, ttnn.float32)
        if upstream.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            upstream = ttnn.to_memory_config(upstream, ttnn.DRAM_MEMORY_CONFIG)
        return (launch(inputs[0], keep, inverse, upstream),)

    return d.op(forward, backward, errors)
