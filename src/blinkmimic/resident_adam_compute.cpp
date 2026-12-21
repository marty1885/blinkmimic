#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"
#include "llk_sfpu/ckernel_sfpu_sqrt.h"

namespace ckernel::sfpu {
void scale_gradient() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat gradient = sfpi::dst_reg[32 + i];
        const sfpi::vFloat scale = sfpi::dst_reg[6 * 32 + i];
        sfpi::dst_reg[32 + i] = gradient * scale;
    }
}

template <bool Square>
void update_moment(uint32_t beta_bits, uint32_t weight_bits) {
    constexpr uint32_t moment = Square ? 3 * 32 : 2 * 32;
    for (uint32_t i = 0; i < 32; ++i) {
        sfpi::vFloat g = sfpi::dst_reg[32 + i];
        if constexpr (Square) {
            g = g * g;
        }
        const auto weight = sfpi::as<sfpi::vFloat>(sfpi::vUInt(weight_bits));
        g = g * weight;
        const auto beta = sfpi::as<sfpi::vFloat>(sfpi::vUInt(beta_bits));
        const sfpi::vFloat previous = sfpi::dst_reg[moment + i];
        sfpi::dst_reg[moment + i] = previous * beta + g;
    }
}

void normalizer() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat v = sfpi::dst_reg[3 * 32 + i];
        auto denom = _calculate_sqrt_body_<false, false, false>(v);
        const sfpi::vFloat eps = sfpi::dst_reg[5 * 32 + i];
        sfpi::dst_reg[5 * 32 + i] = denom + eps;
    }
}

void update_weight() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat denominator = sfpi::dst_reg[5 * 32 + i];
        auto delta = sfpu_reciprocal<false>(denominator);
        const sfpi::vFloat m = sfpi::dst_reg[2 * 32 + i];
        delta = delta * m;
        const sfpi::vFloat rate = sfpi::dst_reg[4 * 32 + i];
        delta = delta * rate;
        const sfpi::vFloat weight = sfpi::dst_reg[i];
        sfpi::dst_reg[i] = weight - delta;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t in = 0, scalars = 1, out = 16;
    constexpr uint32_t scalar_count = get_compile_time_arg_val(0);
    constexpr bool mixed = get_compile_time_arg_val(1);
    const uint32_t segments = get_arg_val<uint32_t>(0);
    const uint32_t b1 = get_arg_val<uint32_t>(1), b2 = get_arg_val<uint32_t>(2);
    const uint32_t w1 = get_arg_val<uint32_t>(3), w2 = get_arg_val<uint32_t>(4);
    CircularBuffer input(in), constants(scalars), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    constants.wait_front(scalar_count);
    for (uint32_t segment = 0; segment < segments; ++segment) {
        const uint32_t steps = get_arg_val<uint32_t>(5 + 2 * segment);
        const bool narrow = mixed && get_arg_val<uint32_t>(6 + 2 * segment);
        for (uint32_t i = 0; i < steps; ++i) {
            input.wait_front(4);
            output.reserve_back(3);
            tile_regs_acquire();
            if (narrow) {
                cb_wait_front(2, 1);
                reconfig_data_format(2, 2);
                copy_init(2);
                copy_tile(2, 0, 1);
                reconfig_data_format(in, in);
                copy_init(in);
                copy_tile(in, 0, 0);
                copy_tile(in, 2, 2);
                copy_tile(in, 3, 3);
            } else {
                for (uint32_t slot = 0; slot < 4; ++slot) {
                    copy_tile(in, slot, slot);
                }
            }
            copy_tile(scalars, 0, 4);
            copy_tile(scalars, 1, 5);
            if constexpr (scalar_count == 3) {
                copy_tile(scalars, 2, 6);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::scale_gradient, 0, VectorMode::None)));
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::update_moment<false>, 0, VectorMode::None, b1, w1)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::update_moment<true>, 0, VectorMode::None, b2, w2)));
            MATH((ckernel::sfpu::sqrt_init<false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::normalizer, 0, VectorMode::None)));
            MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::update_weight, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out);
            pack_tile(2, out);
            pack_tile(3, out);
            tile_regs_release();
            output.push_back(3);
            input.pop_front(4);
            if (narrow) {
                cb_pop_front(2, 1);
            }
        }
    }
    constants.pop_front(scalar_count);
}
