"""Bias gradients directly from BF16 projection gradients."""

from pathlib import Path

import ttnn


def sum_bf16(gradient):
    rows, width = gradient.shape[2], gradient.shape[3]
    if (gradient.dtype != ttnn.bfloat16 or gradient.device().arch() != ttnn.Arch.BLACKHOLE
            or rows < 640 or rows % 32 or tuple(gradient.shape)[:2] != (1, 1)
            or gradient.layout != ttnn.TILE_LAYOUT or gradient.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or tuple(gradient.tile.tile_shape) != (32, 32)
            or gradient.padded_shape != (1, 1, rows, (width + 31) // 32 * 32)
            or gradient.tile.transpose_of_faces or gradient.tile.transpose_within_face):
        return None
    try:
        from ._blinkmimic_norm import finish_bias_partials
    except ImportError:
        return None

    device = gradient.device()
    grid = device.compute_with_storage_grid_size()
    columns, height = (width + 31) // 32, rows // 32
    # Match the interleaved FP32 height reducer's split. Widening BF16
    # values in the input registers is exact, and both folds keep their order.
    bands = min(grid.x * grid.y // columns, height)
    if bands < 1:
        return None
    rows_per_band = (height + bands - 1) // bands
    partials = ttnn.empty((1, 1, bands, columns * 32), device=device, dtype=ttnn.float32,
                          layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    available = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    _, cores, jobs, _, _, _ = ttnn.split_work_to_cores(available, bands * columns)
    reader, compute, writer = (ttnn.RuntimeArgs() for _ in range(3))
    work = 0
    for rect in jobs.ranges():
        for x in range(rect.start.x, rect.end.x + 1):
            for y in range(rect.start.y, rect.end.y + 1):
                band, column = divmod(work, columns)
                start = band * rows_per_band
                count = max(0, min(rows_per_band, height - start))
                reader[x][y] = [gradient.buffer_address(), column, start, count]
                compute[x][y] = [count]
                writer[x][y] = [partials.buffer_address(), band, column]
                work += 1
    assert work == bands * columns

    path = str(Path(__file__).with_name("resident_bias_reduce_dataflow.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=path, source_type=source, core_ranges=cores,
                              compile_time_args=[columns, *ttnn.TensorAccessorArgs(gradient).get_compile_time_args()],
                              runtime_args=reader, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(Path(__file__).with_name("resident_bias_reduce.cpp")),
                              source_type=source, core_ranges=cores, runtime_args=compute, config=config),
        ttnn.KernelDescriptor(kernel_source=path, source_type=source, core_ranges=cores,
                              compile_time_args=[columns, *ttnn.TensorAccessorArgs(partials).get_compile_time_args()],
                              runtime_args=writer, config=ttnn.WriterConfigDescriptor(),
                              defines=[("WRITE_BIAS_PARTIAL", "1")]),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=size * count, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)])
        for index, dtype, size, count in ((0, ttnn.bfloat16, 2048, 16), (16, ttnn.float32, 4096, 1))
    ]
    ttnn.generic_op([gradient, partials], ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=[]))
    return finish_bias_partials(partials, width)
