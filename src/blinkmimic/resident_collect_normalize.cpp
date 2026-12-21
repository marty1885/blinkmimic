#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t in = 0, norm = 1, out = 16;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const bool apply_norm = get_arg_val<uint32_t>(1) != 0;
    CircularBuffer input(in), constants(norm), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    if (apply_norm) {
        constants.wait_front(2);
    }
    for (uint32_t i = 0; i < count; ++i) {
        input.wait_front(1);
        output.reserve_back(1);
        tile_regs_acquire();
        copy_tile(in, 0, 0);
        if (apply_norm) {
            copy_tile(norm, 0, 1);
            copy_tile(norm, 1, 2);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
        output.push_back(1);
        input.pop_front(1);
    }
    if (apply_norm) {
        constants.pop_front(2);
    }
}
