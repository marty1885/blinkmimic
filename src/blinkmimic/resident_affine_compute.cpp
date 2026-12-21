#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void center_uniform() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat u = sfpi::dst_reg[i];
        sfpi::dst_reg[i] = u + u - 1.0f;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t x = 0, factors = 1, out = 16;
    constexpr uint32_t constants = get_compile_time_arg_val(0);
    constexpr bool bf16_output = get_compile_time_arg_val(1) != 0;
    constexpr auto fp32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    constexpr uint32_t block = 8, chunk = 4;
    const uint32_t jobs = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(x, out);

    for (uint32_t job = 0; job < jobs; ++job) {
        const uint32_t rows = get_arg_val<uint32_t>(1 + job);
        cb_wait_front(factors, constants);
        for (uint32_t row = 0; row < rows; row += block) {
            const uint32_t n = rows - row < block ? rows - row : block;
            cb_wait_front(x, block);
            cb_reserve_back(out, block);
            for (uint32_t base = 0; base < n; base += chunk) {
                const uint32_t count = n - base < chunk ? n - base : chunk;
                tile_regs_acquire();
                copy_init(x);
                for (uint32_t i = 0; i < count; ++i) {
                    copy_tile(x, base + i, 3 + i);
                }
                unary_bcast_init<BroadcastType::ROW>(factors);
                for (uint32_t i = 0; i < constants; ++i) {
                    unary_bcast<BroadcastType::ROW>(factors, i, i);
                }
                unary_bcast_uninit<BroadcastType::ROW>(factors);
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t v = 3 + i;
                    if constexpr (constants == 3) {
                        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::center_uniform, v, VectorMode::None)));
                        mul_binary_tile_init();
                        mul_binary_tile(v, 2, v);
                    }
                    sub_binary_tile_init();
                    sub_binary_tile(v, 0, v);
                    mul_binary_tile_init();
                    mul_binary_tile(v, 1, v);
                }
                if constexpr (bf16_output) {
                    typecast_tile_init<fp32, bf16>();
                    for (uint32_t i = 0; i < count; ++i) {
                        typecast_tile<fp32, bf16>(3 + i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < count; ++i) {
                    pack_tile(3 + i, out);
                }
                tile_regs_release();
            }
            cb_push_back(out, block);
            cb_pop_front(x, block);
        }
        cb_pop_front(factors, constants);
    }
}
