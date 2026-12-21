#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t in = 0, out = 16, batch = 8;
    const uint32_t rows = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    add_binary_tile_init();
    tile_regs_acquire();
    if (rows == 0) {
        fill_tile_init();
        fill_tile(0, 0.0f);
    } else {
        // Fold complete tiles in the same order as the FP32 height reduction.
        for (uint32_t first = 0; first < rows; first += batch) {
            const uint32_t count = rows - first < batch ? rows - first : batch;
            input.wait_front(count);
            for (uint32_t tile = 0; tile < count; ++tile) {
                if (first + tile == 0) {
                    copy_tile(in, tile, 0);
                } else {
                    copy_tile(in, tile, 1);
                    add_binary_tile(0, 1, 0);
                }
            }
            input.pop_front(count);
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0, 1, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    output.reserve_back(1);
    pack_tile(0, out);
    tile_regs_release();
    output.push_back(1);
}
