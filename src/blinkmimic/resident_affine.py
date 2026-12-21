"""Normalize tiled features in one device pass."""

import os
from math import ceil
from pathlib import Path

import ttnn

from . import resident_ops as d


def launch(x, mean, scale, *, disturbance=None, output_dtype=ttnn.float32):
    if len(x.shape) != 4 or output_dtype not in (ttnn.float32, ttnn.bfloat16):
        return None
    rows, width = x.shape[2], x.shape[3]
    padded_width = ceil(width / 32) * 32
    device = x.device()
    constants = (mean, scale) if disturbance is None else (mean, scale, disturbance)
    if (device.arch() != ttnn.Arch.BLACKHOLE or rows < 1024 or rows % 32 or width < 32
            or tuple(x.shape) != (1, 1, rows, width)
            or tuple(x.padded_shape) != (1, 1, rows, padded_width)
            or any(tuple(v.shape) != (1, 1, 1, width)
                   or tuple(v.padded_shape) != (1, 1, 32, padded_width) for v in constants)
            or any(v.dtype != ttnn.float32 or v.layout != ttnn.TILE_LAYOUT
                   or v.memory_config() != ttnn.DRAM_MEMORY_CONFIG or tuple(v.tile.tile_shape) != (32, 32)
                   or v.tile.transpose_within_face or v.tile.transpose_of_faces for v in (x, *constants))):
        return None

    grid = device.compute_with_storage_grid_size()
    cols = ceil(width / 32)
    bands = rows // 32
    per_col = min(bands, max(1, (grid.x * grid.y) // cols))
    height = ceil(bands / per_col)
    jobs = [(col, row, min(height, bands - row))
            for col in range(cols) for row in range(0, bands, height)]
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, len(jobs))
    bf16_output = output_dtype == ttnn.bfloat16
    output_bytes = 2048 if bf16_output else 4096
    value = ttnn.empty(x.shape, device=device, dtype=output_dtype, layout=ttnn.TILE_LAYOUT)
    reader, writer, compute = (ttnn.RuntimeArgs() for _ in range(3))
    start = 0
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for i in range(rect.start.x, rect.end.x + 1):
                for j in range(rect.start.y, rect.end.y + 1):
                    assignment = jobs[start:start + count]
                    coordinates = [v for job in assignment for v in job]
                    reader[i][j] = [x.buffer_address(), count, *(c.buffer_address() for c in constants), *coordinates]
                    writer[i][j] = [value.buffer_address(), count, *coordinates]
                    compute[i][j] = [count, *(length for _, _, length in assignment)]
                    start += count
    assert start == len(jobs)
    flow = str(Path(__file__).with_name("resident_affine_dataflow.cpp"))
    math = str(Path(__file__).with_name("resident_affine_compute.cpp"))
    path_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
    flow_args = [cols, len(constants), output_bytes, *ttnn.TensorAccessorArgs(x).get_compile_time_args()]
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=path_type, core_ranges=cores,
                              compile_time_args=flow_args, runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=math, source_type=path_type, core_ranges=cores,
                              compile_time_args=[len(constants), int(bf16_output)], runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=path_type, core_ranges=cores,
                              compile_time_args=flow_args, runtime_args=writer,
                              defines=[("AFFINE_WRITER", "1")], config=ttnn.WriterConfigDescriptor()),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=dtype, page_size=size)])
        for index, pages, size, dtype in ((0, 16, 4096, ttnn.float32), (1, len(constants) * 2, 4096, ttnn.float32),
                                         (16, 16, output_bytes, output_dtype))
    ]
    ttnn.generic_op([x, *constants, value], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return value


def normalize(tensor, mean, scale, output_dtype):
    if mean.get_requires_grad() or scale.get_requires_grad():
        return None
    values = tuple(map(d.raw, (tensor, mean, scale)))
    raw_scale = values[2]
    direct_dtype = output_dtype if (output_dtype == ttnn.bfloat16
                                   and os.environ.get("BLINKMIMIC_AFFINE_PACK_BF16", "1") == "1") else ttnn.float32
    value = launch(*values, output_dtype=direct_dtype)
    if value is None:
        return None
    from ttml import autograd

    ctx = d.context()
    if not tensor.get_requires_grad() or ctx.get_gradient_mode() != autograd.GradMode.ENABLED:
        return d.cast(d.leaf(value), output_dtype)
    output = autograd.create_tensor(value)

    def backward():
        gradient = ttnn.typecast(output.get_grad(), ttnn.float32)
        tensor.add_grad(ttnn.multiply(gradient, raw_scale))

    output.set_node(ctx.add_backward_node(backward, autograd.get_links((tensor,))))
    return d.cast(output, output_dtype)


def column_stats(value):
    """Calculate column moments using one materialized centered-square pass."""
    if (len(value.shape) != 4 or value.shape[2] < 1024 or value.shape[2] % 32
            or tuple(value.shape)[:3] != tuple(value.padded_shape)[:3]
            or value.dtype != ttnn.float32 or value.layout != ttnn.TILE_LAYOUT
            or value.device().arch() != ttnn.Arch.BLACKHOLE
            or value.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or tuple(value.tile.tile_shape) != (32, 32)
            or value.tile.transpose_within_face or value.tile.transpose_of_faces):
        return None
    # Height reduction treats every column independently. Expose the padded
    # columns as logical columns so the SDK skips cloning to clear them.
    width = value.shape[3]
    if width != value.padded_shape[3]:
        try:
            from ._blinkmimic_norm import column_view
        except ImportError:
            return None
        value = column_view(value, value.padded_shape[3])
    mean = ttnn.mean(value, dim=2, keepdim=True)
    centered_square = ttnn.subtract(value, mean, activations=[ttnn.UnaryOpType.SQUARE])
    variance = ttnn.mean(centered_square, dim=2, keepdim=True)
    if width != value.shape[3]:
        mean = column_view(mean, width)
        variance = column_view(variance, width)
    return mean, variance
