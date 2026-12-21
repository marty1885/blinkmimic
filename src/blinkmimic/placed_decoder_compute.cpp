// One tile column of a decoder projection per worker.
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/elu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t input = get_compile_time_arg_val(0);
    constexpr uint32_t inner = get_compile_time_arg_val(1);
    constexpr bool elu = get_compile_time_arg_val(2);
    constexpr uint32_t block = get_compile_time_arg_val(3);
    constexpr bool batched_k = get_compile_time_arg_val(4);
    constexpr uint32_t weight = 1, bias = 2, out = 16;
    constexpr auto float32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bfloat16 = static_cast<uint32_t>(DataFormat::Float16_b);
    const uint32_t rows = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(input, weight, out);
    matmul_init(input, weight);
    cb_wait_front(weight, inner);
    cb_wait_front(bias, 1);
    for (uint32_t start = 0; start < rows; start += block) {
        const uint32_t count = rows - start < block ? rows - start : block;
        {
            DeviceZoneScopedN("decoder-input-wait");
            cb_wait_front(input, count * inner);
        }
        cb_reserve_back(out, count);
        tile_regs_acquire();
        {
            DeviceZoneScopedN("decoder-matmul");
            if constexpr (batched_k) {
                matmul_block_init<true>(input, weight, 0, 1, count, inner);
                matmul_block_k<true>(input, weight, 0, 0, 0, 0, 1, count, inner, inner, 1);
            } else {
                matmul_init(input, weight);
                for (uint32_t k = 0; k < inner; ++k) {
                    for (uint32_t row = 0; row < count; ++row) {
                        matmul_tiles(input, weight, row * inner + k, k, row);
                    }
                }
            }
        }
        unary_bcast_init<BroadcastType::ROW>(bias);
        unary_bcast<BroadcastType::ROW>(bias, 0, 4);
        unary_bcast_uninit<BroadcastType::ROW>(bias);
        add_binary_tile_init();
        for (uint32_t row = 0; row < count; ++row) {
            add_binary_tile(row, 4, row);
        }
        if constexpr (elu) {
            typecast_tile_init<float32, bfloat16>();
            for (uint32_t row = 0; row < count; ++row) {
                typecast_tile<float32, bfloat16>(row);
            }
            elu_tile_init();
            for (uint32_t row = 0; row < count; ++row) {
                elu_tile(row, 0x3f800000);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t row = 0; row < count; ++row) {
            pack_tile(row, out);
        }
        tile_regs_release();
        cb_push_back(out, count);
        cb_pop_front(input, count * inner);
    }
    cb_pop_front(bias, 1);
    cb_pop_front(weight, inner);
}
