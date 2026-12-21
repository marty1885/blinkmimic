"""Use the compressed decoder activation directly in the BF16 ELU adjoint."""

from math import prod
from pathlib import Path

import ttnn


def execute(grad, activation, destination):
    device = grad.device()
    output = ttnn.empty_like(grad, memory_config=ttnn.DRAM_MEMORY_CONFIG) if destination is None else destination
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    tiles = prod(grad.padded_shape) // 1024
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, tiles)
    reader, compute, writer = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    offset = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    reader[x][y] = [offset, count, grad.buffer_address(), activation.buffer_address()]
                    compute[x][y] = [count]
                    writer[x][y] = [offset, count, output.buffer_address()]
                    offset += count
    assert offset == tiles
    flow = str(Path(__file__).with_name("resident_elu_mixed_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_elu_adjoint.cpp"))
    path_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    args = [*ttnn.TensorAccessorArgs(grad).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(activation).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(output).get_compile_time_args()]
    formats = [("ELU_BF16_ACTIVATION", "1")] if activation.dtype == ttnn.bfloat16 else []
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=path_type, core_ranges=cores,
                              compile_time_args=args, runtime_args=reader, config=ttnn.ReaderConfigDescriptor(), defines=formats),
        ttnn.KernelDescriptor(kernel_source=math, source_type=path_type, core_ranges=cores,
                              runtime_args=compute, defines=[("MIXED_ELU_RESULTS", "1")],
                              config=ttnn.ComputeConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=path_type, core_ranges=cores,
                              compile_time_args=args, runtime_args=writer, defines=[("ELU_WRITER", "1"), *formats],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    buffers = []
    activation_size = 2048 if formats else 1088
    for index, size, dtype in ((0, 2048, ttnn.bfloat16), (1, activation_size, activation.dtype),
                               (8, 2048, ttnn.bfloat16), (9, 2048, ttnn.bfloat16),
                               (16, 2048, ttnn.bfloat16)):
        buffers.append(ttnn.CBDescriptor(
            total_size=2 * size, core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)],
        ))
    ttnn.generic_op([grad, activation, output], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return output
