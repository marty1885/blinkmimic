#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void elu_slope() {
    using namespace sfpi;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32; ++i) {
        const vFloat y = dst_reg[32 + i];
        vFloat slope = 1.0f;
        v_if(y <= 0.0f) { slope = 1.0f + y; } v_endif;
        dst_reg[32 + i] = slope;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t gradient = 0, weights = 1, activation = 4, out = 16;
    constexpr auto fp32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    compute_kernel_hw_startup<SrcOrder::Reverse>(gradient, weights, out);
    matmul_init(gradient, weights);
    cb_wait_front(weights, 1);
    for (uint32_t row = 0; row < 4; ++row) {
        {
            DeviceZoneScopedN("decoder-dx-input-wait");
            cb_wait_front(gradient, 1);
            cb_wait_front(activation, 1);
        }
        cb_reserve_back(out, 1);
        tile_regs_acquire();
        {
            DeviceZoneScopedN("decoder-dx-matmul");
            matmul_init(gradient, weights);
            matmul_tiles(gradient, weights, 0, 0, 0);
        }
        {
            DeviceZoneScopedN("decoder-dx-elu-epilogue");
            copy_init(activation);
            copy_tile(activation, 0, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::elu_slope, 0, VectorMode::None)));
            // Keep the BF16 gradient and slope boundaries of the separate operations.
            typecast_tile_init<fp32, bf16>();
            typecast_tile<fp32, bf16>(0);
            typecast_tile<fp32, bf16>(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
        cb_push_back(out, 1);
        cb_pop_front(gradient, 1);
        cb_pop_front(activation, 1);
    }
    cb_pop_front(weights, 1);
}
