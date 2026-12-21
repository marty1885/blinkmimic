#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"

void kernel_main() {
    constexpr bool bf16 = get_compile_time_arg_val(0) == 2048;
    constexpr bool scale = get_compile_time_arg_val(1);
    constexpr bool clip = get_compile_time_arg_val(2);
    constexpr uint32_t input = 0, output = 16, batch = 4, factor = 8;
    const uint32_t segments = get_arg_val<uint32_t>(0);
    const uint32_t clip_bits = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(input, output);
    if constexpr (scale) {
        cb_wait_front(1, 1);
        tile_regs_acquire();
        reconfig_data_format(1, 1);
        unary_bcast_init<BroadcastType::SCALAR>(1);
        unary_bcast<BroadcastType::SCALAR>(1, 0, 0);
        unary_bcast_uninit<BroadcastType::SCALAR>(1);
        tile_regs_commit();
        pack_and_push(0, factor);
        cb_wait_front(factor, 1);
    }
    for (uint32_t segment = 0; segment < segments; ++segment) {
        const uint32_t count = get_arg_val<uint32_t>(2 + 2 * segment);
        const uint32_t operands = get_arg_val<uint32_t>(3 + 2 * segment);
        for (uint32_t first = 0; first < count; first += batch) {
            const uint32_t live = std::min<uint32_t>(batch, count - first);
            cb_wait_front(input, batch * operands);
            cb_reserve_back(output, batch);
            for (uint32_t i = 0; i < live; ++i) {
                tile_regs_acquire();
                reconfig_data_format(input, input);
                copy_init(input);
                copy_tile(input, i, 0);
                if constexpr (scale) {
                    reconfig_data_format(factor, factor);
                    copy_init(factor);
                    copy_tile(factor, 0, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    if constexpr (clip) {
                        clamp_tile_init();
                        clamp_tile(0, clip_bits ^ 0x80000000u, clip_bits);
                    }
                    if constexpr (bf16) {
                        constexpr auto f32 = static_cast<uint32_t>(DataFormat::Float32);
                        constexpr auto b16 = static_cast<uint32_t>(DataFormat::Float16_b);
                        typecast_tile_init<f32, b16>();
                        typecast_tile<f32, b16>(0);
                    }
                } else {
                    add_binary_tile_init();
                    for (uint32_t operand = 1; operand < operands; ++operand) {
                        copy_tile(input, operand * batch + i, 1);
                        add_binary_tile(0, 1, 0);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(output);
                pack_tile<true>(0, output, i);
                tile_regs_release();
            }
            cb_push_back(output, batch);
            cb_pop_front(input, batch * operands);
        }
    }
}
