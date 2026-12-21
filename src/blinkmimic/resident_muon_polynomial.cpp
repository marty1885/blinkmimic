#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr bool correction = get_compile_time_arg_val(0);
    constexpr uint32_t in = 0, scratch = 8, out = 16;
    constexpr uint32_t terms = correction ? 2 : 1;
    constexpr uint32_t right = correction ? scratch : in;
    // Standalone BF16 scalar multiply narrows the coefficients before multiplying.
    constexpr float a = correction ? -4.78125f : 3.4375f;
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, scratch, out);
    for (uint32_t tile = 0; tile < count; ++tile) {
        cb_wait_front(in, 2);
        cb_reserve_back(scratch, terms);
        tile_regs_acquire();
        copy_init(in);
        copy_tile(in, 0, 0);
        if constexpr (correction) {
            copy_tile(in, 1, 1);
        }
        fill_tile_init();
        fill_tile(2, a);
        if constexpr (correction) {
            fill_tile(3, 2.03125f);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        if constexpr (correction) {
            mul_binary_tile(1, 3, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < terms; ++i) {
            pack_tile(i, scratch);
        }
        tile_regs_release();
        cb_push_back(scratch, terms);

        cb_wait_front(scratch, terms);
        cb_reserve_back(out, 1);
        tile_regs_acquire();
        add_init(scratch, right);
        add_tiles(scratch, right, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
        cb_push_back(out, 1);
        cb_pop_front(scratch, terms);
        cb_pop_front(in, 2);
    }
}
