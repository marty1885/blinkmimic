#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <uint32_t Vectors>
void square_norm() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat x = dst_reg[32 + i], y = dst_reg[64 + i], z = dst_reg[96 + i];
        dst_reg[128 + i] = x * x + y * y + z * z + 1.0e-12f;
    }
}

template <uint32_t Vectors>
void angle_argument() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat w = setsgn(vFloat(dst_reg[i]), 0);
        const vFloat n = dst_reg[128 + i];
        vFloat small = w, large = n;
        v_if(n <= w) { small = n; large = w; } v_endif;
        dst_reg[160 + i] = large;
        dst_reg[192 + i] = small;
    }
}

template <uint32_t Vectors>
void angle_ratio() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        dst_reg[160 + i] = vFloat(dst_reg[160 + i]) * vFloat(dst_reg[192 + i]);
        dst_reg[192 + i] = vFloat(dst_reg[128 + i]);
    }
}

template <uint32_t Vectors>
void log_components() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat w = dst_reg[i];
        const vFloat n = dst_reg[128 + i];
        vFloat angle = dst_reg[160 + i];
        v_if(n > setsgn(w, 0)) { angle = 1.5707963267948966f - angle; } v_endif;
        const vFloat factor = 2.0f * angle * vFloat(dst_reg[192 + i]);
        vFloat signed_factor = factor;
        v_if(w < 0.0f) { signed_factor = -factor; } v_endif;
#pragma GCC unroll 3
        for (uint32_t q = 1; q < 4; ++q) {
            dst_reg[q * 32 + i] = vFloat(dst_reg[q * 32 + i]) * signed_factor;
        }
        dst_reg[160 + i] = factor;
    }
}

template <uint32_t Vectors>
void adjoint_norm_dot() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat x = dst_reg[32 + i], y = dst_reg[64 + i], z = dst_reg[96 + i];
        const vFloat n2 = x * x + y * y + z * z + 1.0e-12f;
        const vFloat w = dst_reg[i];
        dst_reg[224 + i] = w * w + n2;
        const vFloat dot = x * vFloat(dst_reg[128 + i]) + y * vFloat(dst_reg[160 + i])
                         + z * vFloat(dst_reg[192 + i]);
        dst_reg[160 + i] = dot;
        dst_reg[192 + i] = n2;
    }
}

template <uint32_t Vectors>
void adjoint_scales() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat w = dst_reg[i];
        const vFloat inv_denom = dst_reg[224 + i];
        const vFloat dot = dst_reg[160 + i];
        vFloat dw = -2.0f * dot * inv_denom;
        v_if(w == 0.0f) { dw = 0.0f; } v_endif;
        dst_reg[160 + i] = dw;
        vFloat direct = dst_reg[128 + i];
        vFloat radial = (2.0f * setsgn(w, 0) * inv_denom - direct)
                      * dot * vFloat(dst_reg[192 + i]);
        v_if(w < 0.0f) { direct = -direct; radial = -radial; } v_endif;
        dst_reg[i] = direct;
        dst_reg[224 + i] = radial;
    }
}

template <uint32_t Vectors, uint32_t Q>
void adjoint_component() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat x = dst_reg[Q * 32 + i], upstream = dst_reg[192 + i];
        dst_reg[Q * 32 + i] = upstream * vFloat(dst_reg[i]) + x * vFloat(dst_reg[224 + i]);
    }
}
}  // namespace ckernel::sfpu
#endif

template <uint32_t Vectors, uint32_t Q>
void compute_adjoint_component() {
    copy_tile(0, Q + 3, 6);
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::adjoint_component<Vectors, Q>, 0, VectorMode::None)));
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr bool face = get_compile_time_arg_val(1);
    constexpr uint32_t vectors = face ? 8 : 32;
    constexpr auto mode = face ? VectorMode::None : VectorMode::RC;
    constexpr uint32_t in = 0, out = 16;
    constexpr uint32_t inputs = reverse ? 8 : 4;
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    for (uint32_t tile = 0; tile < count; ++tile) {
        cb_wait_front(in, inputs);
        cb_reserve_back(out, 4);
        tile_regs_acquire();
        for (uint32_t field = 0; field < inputs; ++field) {
            copy_tile(in, field, field);
        }
        if constexpr (reverse) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::adjoint_norm_dot<vectors>, 0, VectorMode::None)));
            recip_tile_init<ReciprocalDestAcc::FP32>();
            recip_tile<ReciprocalDestAcc::FP32>(6, mode);
            recip_tile<ReciprocalDestAcc::FP32>(7, mode);
            copy_tile(in, 7, 4);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::adjoint_scales<vectors>, 0, VectorMode::None)));
            compute_adjoint_component<vectors, 1>();
            compute_adjoint_component<vectors, 2>();
            compute_adjoint_component<vectors, 3>();
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::square_norm<vectors>, 0, VectorMode::None)));
            sqrt_tile_init();
            sqrt_tile(4);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::angle_argument<vectors>, 0, VectorMode::None)));
            recip_tile_init<ReciprocalDestAcc::FP32>();
            recip_tile<ReciprocalDestAcc::FP32>(5, mode);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::angle_ratio<vectors>, 0, VectorMode::None)));
            recip_tile<ReciprocalDestAcc::FP32>(6, mode);
            atan_tile_init();
            atan_tile(5);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::log_components<vectors>, 0, VectorMode::None)));
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (reverse) {
            pack_tile(5, out);
        }
        pack_tile(1, out);
        pack_tile(2, out);
        pack_tile(3, out);
        if constexpr (!reverse) {
            pack_tile(5, out);
        }
        tile_regs_release();
        cb_push_back(out, 4);
        cb_pop_front(in, inputs);
    }
}
