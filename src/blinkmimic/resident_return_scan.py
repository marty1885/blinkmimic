"""Actor objective and critic lambda targets on packed, time-major tiles."""

from pathlib import Path
import struct

import ttnn

from . import resident_ops as d


def supported(rewards, survival, values, batch, horizon, *, critic=False):
    if batch % 32 or not 1 <= horizon <= 32:
        return False
    shape = (1, 1, batch * horizon, 1)
    value_shape = (1, 1, batch * (horizon + 1) if critic else batch, 1)
    return all(
        tuple(value.shape) == expected and value.dtype == ttnn.float32 and
        value.layout == ttnn.TILE_LAYOUT and value.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        for value, expected in zip(map(d.raw, (rewards, survival, values)), (shape, shape, value_shape), strict=True)
    )


def float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def launch(inputs, batch, horizon, gamma, lam, *, backward=False, critic=False):
    mode = 1 if backward else 2 if critic else 0
    device = inputs[0].device()
    shape = inputs[0].shape
    batch_shape = (1, 1, batch, 1)
    shapes = (shape, shape, batch_shape) if backward else (shape if critic else batch_shape,)
    outputs = tuple(ttnn.empty(size, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for size in shapes)

    grid = device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    pages = batch // 32
    _, cores, large, small, high, low = ttnn.split_work_to_cores(all_cores, 2 * pages)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    sources = [value.buffer_address() for value in inputs]
    destinations = [value.buffer_address() for value in outputs]
    scalars = [float_bits(gamma), float_bits(lam), float_bits(1.0 - lam)]
    start = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [start, count, *sources]
                    compute[x][y] = [count, *scalars]
                    writer[x][y] = [start, count, *destinations]
                    start += count

    dataflow = str(Path(__file__).with_name("resident_return_scan_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_return_scan_compute.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = [mode, horizon, pages, *ttnn.TensorAccessorArgs(inputs[0]).get_compile_time_args()]
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=source, core_ranges=cores,
                              compile_time_args=args, runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=source, core_ranges=cores,
                              compile_time_args=[mode, horizon], runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=dataflow, source_type=source, core_ranges=cores,
                              compile_time_args=args, runtime_args=writer, defines=[("RETURN_SCAN_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    capacities = [(0, (3 if critic else 2) * horizon + (2 if backward else 1)), (8, 2), (16, 2)]
    if backward:
        capacities.extend(((9, horizon), (17, 2)))
    buffers = [
        ttnn.CBDescriptor(total_size=4096 * capacity, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32,
                                                                       page_size=4096)])
        for index, capacity in capacities
    ]
    ttnn.generic_op([*inputs, *outputs], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return outputs


def actor_objective(rewards, survival, bootstrap, batch, horizon, gamma):
    def forward(*values):
        return launch(values, batch, horizon, gamma, 0.0)[0]

    def backward(grad, output, values, active):
        if grad.dtype != ttnn.float32:
            grad = ttnn.typecast(grad, ttnn.float32)
        if grad.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            grad = ttnn.to_memory_config(grad, ttnn.DRAM_MEMORY_CONFIG)
        result = launch((*values, grad), batch, horizon, gamma, 0.0, backward=True)
        return tuple(value if enabled else None for value, enabled in zip(result, active, strict=True))

    return d.op(forward, backward, rewards, survival, bootstrap)


def critic_targets(values, rewards, survival, batch, horizon, gamma, lam):
    return d.leaf(launch(tuple(map(d.raw, (rewards, survival, values))), batch, horizon, gamma, lam, critic=True)[0])
