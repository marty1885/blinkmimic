#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
namespace {
inline sfpi::vFloat float_bits(uint32_t bits) {
    return sfpi::as<sfpi::vFloat>(sfpi::vUInt(bits));
}

template <bool Height>
inline sfpi::vFloat difference(uint32_t offset) {
    if constexpr (Height) {
        const auto delta = sfpi::vFloat(sfpi::dst_reg[2 * 32 + offset]) -
                           sfpi::vFloat(sfpi::dst_reg[offset]);
        return sfpi::as<sfpi::vFloat>(column_lanes::rotate_right<7>(sfpi::as<sfpi::vUInt>(delta)));
    } else {
        return sfpi::vFloat(sfpi::dst_reg[3 * 32 + offset]) -
               sfpi::vFloat(sfpi::dst_reg[32 + offset]);
    }
}

inline sfpi::vFloat sign(sfpi::vFloat value) {
    sfpi::vFloat result = 0.0f;
    v_if(value < 0.0f) { result = -1.0f; }
    v_elseif(value > 0.0f) { result = 1.0f; } v_endif;
    return result;
}
}

// The tape interleaves probabilities and signs in columns 0 through 3.
template <bool Height>
void threshold(uint32_t bits) {
    constexpr uint32_t output = Height ? 4 : 5;
    constexpr uint32_t parity = Height ? 0 : 1;
    const auto limit = float_bits(bits);
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t offset = 2 * band;
        sfpi::dst_reg[output * 32 + offset] =
            (sfpi::abs(difference<Height>(offset)) - limit) * (Height ? -50.0f : -25.0f);
    }
    const sfpi::vInt column = (sfpi::vConstTileId >> 1) & 7;
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t offset = 2 * band;
        auto direction = sign(difference<Height>(offset));
        v_if(column != 0) { direction = 0.0f; } v_endif;
        sfpi::dst_reg[7 * 32 + offset + parity].mode<column_lanes::bits>() =
            column_lanes::rotate_right<1>(sfpi::as<sfpi::vUInt>(direction));
    }
}

void combine() {
    const sfpi::vInt column = (sfpi::vConstTileId >> 1) & 7;
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t offset = 2 * band;
        const auto lower = sfpi::vFloat(sfpi::dst_reg[4 * 32 + offset]);
        const auto upright = sfpi::vFloat(sfpi::dst_reg[5 * 32 + offset]);
        auto probability = lower * upright;
        v_if(column != 0) { probability = 0.0f; } v_endif;
        sfpi::dst_reg[6 * 32 + offset] = probability;
        sfpi::dst_reg[6 * 32 + offset + 1] = 0.0f;
        v_if(column == 0) {
            sfpi::dst_reg[7 * 32 + offset] = lower;
            sfpi::dst_reg[7 * 32 + offset + 1] = upright;
        } v_endif;
    }
}

template <bool Height>
void adjoint() {
    constexpr uint32_t output = Height ? 2 : 3;
    constexpr uint32_t parity = Height ? 0 : 1;
    const sfpi::vInt column = (sfpi::vConstTileId >> 1) & 7;
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t offset = 2 * band;
        const auto a = sfpi::vFloat(sfpi::dst_reg[offset + parity]);
        sfpi::vFloat derivative = a * (1.0f - a);
        const auto g = sfpi::vFloat(sfpi::dst_reg[32 + offset]);
        derivative = (g * sfpi::vFloat(sfpi::dst_reg[offset + 1 - parity])) * derivative;
        derivative = derivative * (Height ? -50.0f : -25.0f);
        const auto direction = column_lanes::rotate_right<7>(
            sfpi::dst_reg[offset + parity].mode<column_lanes::bits>());
        derivative = -(derivative * sfpi::as<sfpi::vFloat>(direction));
        v_if(column != 0) { derivative = 0.0f; } v_endif;
        if constexpr (Height) {
            derivative = sfpi::as<sfpi::vFloat>(column_lanes::rotate_right<1>(sfpi::as<sfpi::vUInt>(derivative)));
        }
        sfpi::dst_reg[output * 32 + offset] = derivative;
        sfpi::dst_reg[output * 32 + offset + 1] = 0.0f;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr bool backward = get_compile_time_arg_val(0);
    constexpr uint32_t height = get_compile_time_arg_val(1);
    constexpr uint32_t tilt = get_compile_time_arg_val(2);
    constexpr uint32_t inputs = backward ? 2 : 4;
    constexpr uint32_t outputs = 2;
    constexpr uint32_t in = 0, out = 16;
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    sigmoid_tile_init();
    const uint32_t count = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < count; ++i) {
        input.wait_front(inputs);
        output.reserve_back(outputs);
        tile_regs_acquire();
        for (uint32_t j = 0; j < inputs; ++j) {
            copy_tile(in, j, j);
        }
        if constexpr (backward) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::adjoint<true>, 0, VectorMode::None)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::adjoint<false>, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::threshold<true>, 0, VectorMode::None, height)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::threshold<false>, 0, VectorMode::None, tilt)));
            sigmoid_tile<VectorMode::None>(4);
            sigmoid_tile<VectorMode::None>(5);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::combine, 0, VectorMode::None)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < outputs; ++j) {
            pack_tile((backward ? 2 : 6) + j, out);
        }
        tile_regs_release();
        output.push_back(outputs);
        input.pop_front(inputs);
    }
}
