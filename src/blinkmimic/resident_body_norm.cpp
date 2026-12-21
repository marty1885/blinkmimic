#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t in = 0, out = 16;
constexpr bool reverse = get_compile_time_arg_val(0);
constexpr bool difference = get_compile_time_arg_val(1);
constexpr uint32_t axes = get_compile_time_arg_val(2);

void read_component(uint32_t axis, uint32_t slot) {
    copy_tile(in, axis, slot);
    if constexpr (difference) {
        copy_tile(in, axes + axis, 1);
        sub_binary_tile_init();
        sub_binary_tile(slot, 1, slot);
    }
}
}

void kernel_main() {
    constexpr uint32_t input_count = axes * (difference ? 2 : 1) + (reverse ? 1 : 0);
    constexpr uint32_t output_count = reverse ? axes : 1;
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    for (uint32_t work = 0; work < count; ++work) {
        cb_wait_front(in, input_count);
        cb_reserve_back(out, output_count);
        tile_regs_acquire();
        if constexpr (reverse) {
            copy_tile(in, input_count - 1, 6);
            for (uint32_t axis = 0; axis < axes; ++axis) {
                read_component(axis, 0);
                add_binary_tile_init();
                add_binary_tile(0, 0, 0);
                mul_binary_tile_init();
                mul_binary_tile(6, 0, 2 + axis);
            }
        } else {
            for (uint32_t axis = 0; axis < axes; ++axis) {
                read_component(axis, 0);
                mul_binary_tile_init();
                mul_binary_tile(0, 0, axis == 0 ? 2 : 0);
                if (axis != 0) {
                    add_binary_tile_init();
                    add_binary_tile(2, 0, 2);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < output_count; ++i) {
            pack_tile(2 + i, out);
        }
        tile_regs_release();
        cb_push_back(out, output_count);
        cb_pop_front(in, input_count);
    }
}
