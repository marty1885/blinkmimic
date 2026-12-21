#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <uint32_t Vectors>
void select_branch() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat a = dst_reg[3 * 32 + i];
        const vFloat b = dst_reg[4 * 32 + i];
        const vFloat c = dst_reg[5 * 32 + i];
        vFloat branch = 0.0f;
        vFloat pivot = a + b + c + 1.0f;
        const vFloat x = a - b - c + 1.0f;
        const vFloat y = b - a - c + 1.0f;
        const vFloat z = c - a - b + 1.0f;
        v_if(x > pivot) { pivot = x; branch = 1.0f; } v_endif;
        v_if(y > pivot) { pivot = y; branch = 2.0f; } v_endif;
        v_if(z > pivot) { pivot = z; branch = 3.0f; } v_endif;
        v_if(pivot < 1.0e-10f) { pivot = 1.0e-10f; branch += 4.0f; }
        v_elseif(pivot > 8.0f) { pivot = 8.0f; branch += 4.0f; } v_endif;
        dst_reg[i] = branch;
        dst_reg[32 + i] = pivot;
    }
}

template <uint32_t Vectors>
void seed_quaternion() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat root = dst_reg[32 + i];
        vFloat branch = dst_reg[i];
        v_if(branch >= 4.0f) { branch -= 4.0f; } v_endif;
        dst_reg[64 + i] = root * 2.0f;
#pragma GCC unroll 4
        for (uint32_t q = 0; q < 4; ++q) {
            vFloat value = 0.0f;
            v_if(branch == vFloat(static_cast<float>(q))) { value = root * 0.5f; } v_endif;
            dst_reg[(q + 3) * 32 + i] = value;
        }
    }
}

template <uint32_t Vectors, uint32_t First, uint32_t Second, bool Add>
void quaternion_pair() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        vFloat branch = dst_reg[i];
        const vFloat a = dst_reg[32 + i];
        const vFloat b = dst_reg[7 * 32 + i];
        const vFloat inv_den = dst_reg[64 + i];
        const vFloat value = (Add ? a + b : a - b) * inv_den;
        v_if(branch >= 4.0f) { branch -= 4.0f; } v_endif;
        v_if(branch == static_cast<float>(First)) { dst_reg[(Second + 3) * 32 + i] = value; }
        v_elseif(branch == static_cast<float>(Second)) { dst_reg[(First + 3) * 32 + i] = value; } v_endif;
    }
}

template <uint32_t Vectors>
void quaternion_dot() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        vFloat dot = vFloat(dst_reg[i]) * vFloat(dst_reg[4 * 32 + i]);
#pragma GCC unroll 3
        for (uint32_t q = 1; q < 4; ++q) {
            dot = vFloat(dst_reg[q * 32 + i]) * vFloat(dst_reg[(q + 4) * 32 + i]) + dot;
        }
        dst_reg[i] = dot;
    }
}

template <uint32_t Vectors>
void diagonal() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat branch = dst_reg[32 + i];
        const vFloat inv_den = dst_reg[64 + i];
        const vFloat dot = dst_reg[i];
        vFloat d_p = 0.0f;
        v_if(branch == 0.0f) { d_p = dst_reg[4 * 32 + i]; }
        v_elseif(branch == 1.0f) { d_p = dst_reg[5 * 32 + i]; }
        v_elseif(branch == 2.0f) { d_p = dst_reg[6 * 32 + i]; }
        v_elseif(branch == 3.0f) { d_p = dst_reg[7 * 32 + i]; } v_endif;
        vFloat rad = 0.0f;
        v_if(branch < 4.0f) {
            rad = (d_p - dot * inv_den * 2.0f) * inv_den;
        } v_endif;
#pragma GCC unroll 3
        for (uint32_t q = 0; q < 3; ++q) {
            vFloat value = -rad;
            v_if(branch == 0.0f || branch == static_cast<float>(q + 1)) { value = rad; } v_endif;
            dst_reg[q * 32 + i] = value;
        }
    }
}

template <uint32_t Vectors, uint32_t Imag, uint32_t First, uint32_t Second>
void off_diagonal() {
    using namespace sfpi;
    for (uint32_t i = 0; i < Vectors; ++i) {
        vFloat branch = dst_reg[i];
        const vFloat inv_den = dst_reg[32 + i];
        vFloat antisymmetric = 0.0f;
        vFloat symmetric = 0.0f;
        v_if(branch >= 4.0f) { branch -= 4.0f; } v_endif;
        v_if(branch == 0.0f) { antisymmetric = dst_reg[(Imag + 2) * 32 + i]; }
        v_elseif(branch == static_cast<float>(Imag)) { antisymmetric = dst_reg[64 + i]; } v_endif;
        v_if(branch == static_cast<float>(First)) { symmetric = dst_reg[(Second + 2) * 32 + i]; }
        v_elseif(branch == static_cast<float>(Second)) { symmetric = dst_reg[(First + 2) * 32 + i]; } v_endif;
        dst_reg[6 * 32 + i] = (symmetric + antisymmetric) * inv_den;
        dst_reg[7 * 32 + i] = (symmetric - antisymmetric) * inv_den;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t in = 0, out = 16;

template <uint32_t Vectors, uint32_t First, uint32_t Second, uint32_t A, uint32_t B, bool Add>
void fill_pair() {
    copy_tile(in, A, 1);
    copy_tile(in, B, 7);
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::quaternion_pair<Vectors, First, Second, Add>, 0, VectorMode::None)));
}

template <uint32_t Vectors, uint32_t Imag, uint32_t First, uint32_t Second, uint32_t A, uint32_t B>
void pack_off_diagonal() {
    tile_regs_acquire();
    for (uint32_t field = 0; field < 6; ++field) {
        copy_tile(in, field + 4, field);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::off_diagonal<Vectors, Imag, First, Second>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(6, out, A);
    pack_tile<true>(7, out, B);
    tile_regs_release();
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr bool face = get_compile_time_arg_val(1);
    constexpr uint32_t vectors = face ? 8 : 32;
    constexpr auto mode = face ? VectorMode::None : VectorMode::RC;
    constexpr uint32_t inputs = reverse ? 10 : 9;
    constexpr uint32_t outputs = reverse ? 9 : 6;
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    for (uint32_t tile = 0; tile < count; ++tile) {
        cb_wait_front(in, inputs);
        cb_reserve_back(out, outputs);
        tile_regs_acquire();
        if constexpr (reverse) {
            for (uint32_t field = 0; field < 4; ++field) {
                copy_tile(in, field, field);
                copy_tile(in, field + 6, field + 4);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::quaternion_dot<vectors>, 0, VectorMode::None)));
            copy_tile(in, 4, 1);
            copy_tile(in, 5, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::diagonal<vectors>, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out, 0);
            pack_tile<true>(1, out, 4);
            pack_tile<true>(2, out, 8);
            tile_regs_release();
            pack_off_diagonal<vectors, 1, 2, 3, 7, 5>();
            pack_off_diagonal<vectors, 2, 1, 3, 2, 6>();
            pack_off_diagonal<vectors, 3, 1, 2, 3, 1>();
        } else {
            copy_tile(in, 0, 3);
            copy_tile(in, 4, 4);
            copy_tile(in, 8, 5);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::select_branch<vectors>, 0, VectorMode::None)));
            sqrt_tile_init();
            sqrt_tile(1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::seed_quaternion<vectors>, 0, VectorMode::None)));
            recip_tile_init<ReciprocalDestAcc::FP32>();
            recip_tile<ReciprocalDestAcc::FP32>(2, mode);
            fill_pair<vectors, 0, 1, 7, 5, false>();
            fill_pair<vectors, 0, 2, 2, 6, false>();
            fill_pair<vectors, 0, 3, 3, 1, false>();
            fill_pair<vectors, 1, 2, 1, 3, true>();
            fill_pair<vectors, 1, 3, 2, 6, true>();
            fill_pair<vectors, 2, 3, 5, 7, true>();
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t q = 0; q < 4; ++q) {
                pack_tile(q + 3, out);
            }
            pack_tile(0, out);
            pack_tile(2, out);
            tile_regs_release();
        }
        cb_push_back(out, outputs);
        cb_pop_front(in, inputs);
    }
}
