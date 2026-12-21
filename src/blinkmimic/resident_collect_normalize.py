"""Normalize the packed G1 history directly into the decoder input."""

from pathlib import Path

import ttnn


def assemble(latent, history, center, inverse):
    columns, rows, device = 32, history.shape[2], history.device()
    repeat = ttnn.Shape((1, 1, 32, 1))
    center = ttnn.repeat(ttnn.concat([center] * 10, dim=3), repeat)
    inverse = ttnn.repeat(ttnn.concat([inverse] * 10, dim=3), repeat)
    output = ttnn.empty((1, 1, rows, 1022), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    # A worker owns one feature column over a row partition so it reads its
    # affine constants once. Column zero carries the latent through unchanged.
    partitions = min(rows // 32, (grid.x * grid.y) // columns)
    coords = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)][:columns * partitions]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    read, math, write = (ttnn.RuntimeArgs() for _ in range(3))
    for index, c in enumerate(coords):
        column, partition = divmod(index, partitions)
        begin = partition * (rows // 32) // partitions
        end = (partition + 1) * (rows // 32) // partitions
        values = (history, center, inverse) if column else (latent, center, inverse)
        read[c.x][c.y] = [begin, end - begin, column, *(v.buffer_address() for v in values)]
        math[c.x][c.y] = [end - begin, column]
        write[c.x][c.y] = [begin, end - begin, column, output.buffer_address()]

    root = Path(__file__)
    flow = str(root.with_name("resident_collect_normalize_dataflow.cpp"))
    compute = str(root.with_name("resident_collect_normalize.cpp"))
    source = ttnn.KernelDescriptor.SourceType.FILE_PATH
    accessor = ttnn.TensorAccessorArgs(history).get_compile_time_args()
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores, compile_time_args=accessor,
                              runtime_args=read, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=compute, source_type=source, core_ranges=cores, runtime_args=math,
                              config=config),
        ttnn.KernelDescriptor(kernel_source=flow, source_type=source, core_ranges=cores, compile_time_args=accessor,
                              runtime_args=write, defines=[("NORMALIZE_WRITER", "1")],
                              config=ttnn.WriterConfigDescriptor()),
    ]
    cbs = [
        ttnn.CBDescriptor(total_size=8192, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)])
        for i in (0, 1, 16)
    ]
    ttnn.generic_op([latent, history, center, inverse, output],
                    ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return output
