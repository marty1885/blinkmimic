"""Compute a decoder input gradient and its consuming ELU gate on the same workers."""

import os

import ttnn

from . import placed_decoder


def supported(gradient, weight, activation, destination):
    if (os.environ.get("BLINKMIMIC_DECODER_ELU_DX", "0") != "1" or destination is None
            or gradient.device().arch() != ttnn.Arch.BLACKHOLE):
        return False
    grid = gradient.device().compute_with_storage_grid_size()
    if grid.x < 8 or grid.y < 10:
        return False
    shape = (gradient.shape[3], activation.shape[3])
    if (shape != (29, 256)
            or tuple(weight.shape) != (1, 1, *shape)
            or tuple(gradient.shape) != (1, 1, 1280, shape[0])
            or tuple(activation.shape) != (1, 1, 1280, shape[1])
            or destination.shape != activation.shape):
        return False
    dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    return all(
        t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and t.memory_config() in formats
        and tuple(t.tile.tile_shape) == (32, 32) and not t.tile.transpose_of_faces
        and not t.tile.transpose_within_face
        for t, formats in ((gradient, (dram, l1)), (weight, (dram,)), (activation, (dram,)), (destination, (dram,)))
    )


def run(gradient, weight, activation, destination):
    read, compute, write = (ttnn.RuntimeArgs() for _ in range(3))
    for y in range(10):
        for x in range(8):
            read[x][y] = [4 * y, x, gradient.buffer_address(), weight.buffer_address(),
                          activation.buffer_address()]
            compute[x][y] = []
            write[x][y] = [4 * y, x, destination.buffer_address()]

    cores = placed_decoder.cores(0, 7)
    flow, math = "resident_decoder_elu_dataflow.cpp", "resident_decoder_elu_compute.cpp"
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32] * 64
    kernels = [
        placed_decoder.kernel(flow, cores, placed_decoder.accessors(gradient, weight, activation),
                              read, ttnn.ReaderConfigDescriptor()),
        placed_decoder.kernel(math, cores, [], compute, config),
        placed_decoder.kernel(flow, cores, placed_decoder.accessors(destination),
                              write, ttnn.WriterConfigDescriptor(), "DECODER_ADJOINT_WRITER"),
    ]
    buffers = [
        ttnn.CBDescriptor(total_size=2048 * pages, core_ranges=cores,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=index, data_format=ttnn.bfloat16, page_size=2048)])
        for index, pages in ((0, 2), (1, 1), (4, 2), (16, 2))
    ]
    ttnn.generic_op([gradient, weight, activation, destination],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=[]))
    return destination
