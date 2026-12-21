#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t columns = get_compile_time_arg_val(1);
    constexpr uint32_t block = 4;
    constexpr uint32_t errors = 0, masks = 1, scales = 2, upstream = 3, out = 16;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(errors, out);
    cb_wait_front(scales, columns);
    if constexpr (reverse) {
        cb_wait_front(upstream, 1);
    }
    for (uint32_t start = 0; start < count; start += block) {
        const uint32_t n = count - start < block ? count - start : block;
        cb_wait_front(errors, block);
        cb_wait_front(masks, block);
        cb_reserve_back(out, block);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t column = (first + start + i) % columns;
            tile_regs_acquire();
            copy_init(errors);
            copy_tile(errors, i, 0);
            unary_bcast_init<BroadcastType::ROW>(scales);
            unary_bcast<BroadcastType::ROW>(scales, column, 1);
            unary_bcast_uninit<BroadcastType::ROW>(scales);
            unary_bcast_init<BroadcastType::COL>(masks);
            unary_bcast<BroadcastType::COL>(masks, i, 2);
            unary_bcast_uninit<BroadcastType::COL>(masks);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            if constexpr (reverse) {
                unary_bcast_init<BroadcastType::SCALAR>(upstream);
                unary_bcast<BroadcastType::SCALAR>(upstream, 0, 3);
                unary_bcast_uninit<BroadcastType::SCALAR>(upstream);
                add_binary_tile_init();
                add_binary_tile(0, 0, 0);
                mul_binary_tile_init();
                mul_binary_tile(3, 2, 3);
                mul_binary_tile(3, 0, 0);
                mul_binary_tile(0, 1, 0);
            } else {
                mul_binary_tile(0, 0, 0);
                mul_binary_tile(0, 2, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out);
            tile_regs_release();
        }
        cb_push_back(out, block);
        cb_pop_front(errors, block);
        cb_pop_front(masks, block);
    }
    cb_pop_front(scales, columns);
    if constexpr (reverse) {
        cb_pop_front(upstream, 1);
    }
}
