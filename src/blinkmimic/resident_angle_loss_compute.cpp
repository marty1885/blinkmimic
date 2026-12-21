#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <bool Backward, uint32_t Vectors>
void clip_trace() {
    constexpr float lower = -1.0f + 1e-6f;
    constexpr float upper = 1.0f - 1e-6f;
    for (uint32_t i = 0; i < Vectors; ++i) {
        auto value = (sfpi::vFloat(sfpi::dst_reg[i]) - 1.0f) * 0.5f;
        if constexpr (Backward) {
            sfpi::vFloat live = 1.0f;
            v_if(value < lower || value > upper) { live = 0.0f; } v_endif;
            sfpi::dst_reg[3 * 32 + i] = live;
        }
        v_if(value < lower) { value = lower; }
        v_elseif(value > upper) { value = upper; } v_endif;
        sfpi::dst_reg[i] = value;
        if constexpr (Backward) {
            sfpi::dst_reg[2 * 32 + i] = value * value;
        }
    }
}

template <uint32_t Vectors>
void prepare_rsqrt() {
    for (uint32_t i = 0; i < Vectors; ++i) {
        const auto square = sfpi::vFloat(sfpi::dst_reg[2 * 32 + i]);
        sfpi::dst_reg[2 * 32 + i] = 1.0f - square;
    }
}

template <bool Backward, uint32_t Vectors>
void finish() {
    for (uint32_t i = 0; i < Vectors; ++i) {
        const auto angle = sfpi::vFloat(sfpi::dst_reg[i]);
        if constexpr (Backward) {
            const auto grad = sfpi::vFloat(sfpi::dst_reg[32 + i]);
            auto derivative = grad * (angle * 2.0f);
            derivative = derivative * -sfpi::vFloat(sfpi::dst_reg[2 * 32 + i]);
            derivative = derivative * sfpi::vFloat(sfpi::dst_reg[3 * 32 + i]);
            sfpi::dst_reg[i] = derivative * 0.5f;
        } else {
            sfpi::dst_reg[i] = angle * angle;
        }
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr bool backward = get_compile_time_arg_val(0);
    constexpr bool face = get_compile_time_arg_val(1);
    constexpr uint32_t vectors = face ? 8 : 32;
    constexpr uint32_t pages = backward ? 2 : 1;
    constexpr auto mode = face ? VectorMode::None : VectorMode::RC;
    constexpr uint32_t in = 0, out = 16;
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    const uint32_t count = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < count; ++i) {
        input.wait_front(pages);
        output.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < pages; ++j) {
            copy_tile(in, j, j);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::clip_trace<backward, vectors>, 0, VectorMode::None)));
        acos_tile_init();
        acos_tile(0);
        if constexpr (backward) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::prepare_rsqrt<vectors>, 0, VectorMode::None)));
            rsqrt_tile_init();
            rsqrt_tile(2, mode);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::finish<backward, vectors>, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
        output.push_back(1);
        input.pop_front(pages);
    }
}
