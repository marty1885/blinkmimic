"""Assemble recurrent FP32 feature columns without a row-major staging buffer."""

import os
from pathlib import Path

import ttnn


def execute(values, memory=None):
    if os.environ.get("BLINKMIMIC_NATIVE_FEATURE_CONCAT", "1") != "1" or not 2 <= len(values) <= 16:
        return None
    value = values[0]
    widths = tuple(v.shape[3] for v in values)
    rows, device = value.shape[2], value.device()
    if (memory not in (None, ttnn.DRAM_MEMORY_CONFIG) or value.shape[0] != 1 or value.shape[1] != 1
            or rows < 1024 or rows % 32 or device.arch() != ttnn.Arch.BLACKHOLE
            or sum(widths) > 160 or all(width % 32 == 0 for width in widths)
            or any(width < 1 or width > 160 for width in widths)):
        return None
    if any(v.shape[2] != rows or v.shape[0] != 1 or v.shape[1] != 1
           or v.dtype != ttnn.float32 or v.layout != ttnn.TILE_LAYOUT
           or v.memory_config() != ttnn.DRAM_MEMORY_CONFIG or v.padded_shape[2] != rows
           or v.padded_shape[3] != (v.shape[3] + 31) // 32 * 32
           or tuple(v.tile.tile_shape) != (32, 32) or v.tile.transpose_within_face or v.tile.transpose_of_faces
           for v in values):
        return None

    pages = tuple((width + 31) // 32 for width in widths)
    in_pages, out_pages = sum(pages), (sum(widths) + 31) // 32
    output = ttnn.empty((1, 1, rows, sum(widths)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    total = rows // 16
    _, cores, large, small, high, low = ttnn.split_work_to_cores(available, total)
    read, math, write = (ttnn.RuntimeArgs() for _ in range(3))
    start = 0
    addresses = [x for tensor, tiles in zip(values, pages, strict=True) for x in (tensor.buffer_address(), tiles)]
    for group, count in ((large, high), (small, low)):
        for rect in group.ranges():
            for x in range(rect.start.x, rect.end.x + 1):
                for y in range(rect.start.y, rect.end.y + 1):
                    read[x][y] = [start, count, *addresses]
                    math[x][y] = [count, *widths]
                    write[x][y] = [start, count, output.buffer_address()]
                    start += count
    assert start == total

    flow = str(Path(__file__).with_name("resident_feature_concat_dataflow.cpp"))
    compute = str(Path(__file__).with_name("resident_feature_concat_compute.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    accessor = ttnn.TensorAccessorArgs(value).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=[len(values), in_pages, *accessor], runtime_args=read,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=compute, source_type=source, core_ranges=cores,
                              compile_time_args=[len(values), in_pages, out_pages], runtime_args=math, config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores,
                              compile_time_args=[len(values), out_pages, *accessor], runtime_args=write,
                              defines=[("CONCAT_WRITER", "1")], config=ttnn.WriterConfigDescriptor()),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=2 * 4096 * pages, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=ttnn.float32, page_size=4096)])
        for index, pages in ((0, in_pages), (16, out_pages))
    ]
    ttnn.generic_op([*values, output], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers))
    return output


def join_row_groups(groups):
    """Place each row group's feature join into a view of the final tensor."""
    from . import resident_ops as d

    try:
        from ._blinkmimic_norm import width_concat_descriptor
    except ImportError:
        return d.cat(*(d.cat(*group) for group in groups), dim=2)
    values = tuple(tuple(map(d.raw, group)) for group in groups)
    width = sum(t.shape[3] for t in values[0])
    rows = tuple(group[0].shape[2] for group in values)
    device = values[0][0].device()
    tile_cols = (width + 31) // 32
    bank_count = d.dram_banks(device)
    if (device.arch() != ttnn.Arch.BLACKHOLE
            or any(n % 32 or (n // 32 * tile_cols) % bank_count for n in rows[:-1])
            or any(n % 32 or sum(t.shape[3] for t in group) != width
                   or any(tuple(t.shape)[:3] != (1, 1, n) or t.dtype != ttnn.float32
                          or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
                          or tuple(t.tile.tile_shape) != (32, 32) or t.tile.transpose_within_face
                          or t.tile.transpose_of_faces for t in group)
                   for n, group in zip(rows, values, strict=True))):
        return d.cat(*(d.cat(*group) for group in groups), dim=2)

    output = ttnn.empty((1, 1, sum(rows), width), dtype=ttnn.float32, device=device, layout=ttnn.TILE_LAYOUT)
    work = []
    start = 0
    for n, group in zip(rows, values, strict=True):
        view = ttnn.narrow(output, 2, start, n)
        descriptor = width_concat_descriptor(list(group), view)
        if descriptor is None:
            return d.cat(*(d.cat(*group) for group in groups), dim=2)
        work.append((group, view, descriptor))
        start += n
    for group, view, descriptor in work:
        ttnn.generic_op([*group, view], descriptor)
    return d.leaf(output)
