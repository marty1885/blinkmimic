#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "llk_sfpu/ckernel_sfpu_exp.h"
#include "sfpi.h"

namespace ckernel::sfpu {
namespace {
inline sfpi::vFloat constant(uint32_t bits) {
    return sfpi::as<sfpi::vFloat>(sfpi::vUInt(bits));
}
}

// The reader places the active 16x16 face at offset zero of each CB tile.
// The first column is in the even register of each four-row band.
void track_term(uint32_t slot, uint32_t scale_bits) {
    const auto scale = constant(scale_bits);
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t index = band * 2;
        const auto error = sfpi::vFloat(sfpi::dst_reg[32 * slot + index]);
        const auto exponent = _sfpu_exp_fp32_accurate_(error * scale);
        sfpi::dst_reg[32 * slot + index] = exponent;
        if (slot == 0) {
            sfpi::dst_reg[32 * 6 + index] = exponent;
        } else {
            const auto track = sfpi::vFloat(sfpi::dst_reg[32 * 6 + index]);
            sfpi::dst_reg[32 * 6 + index] = track + (slot >= 4 ? exponent * 0.5f : exponent);
        }
    }
}

void add_penalty() {
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t index = band * 2;
        const auto track = sfpi::vFloat(sfpi::dst_reg[32 * 6 + index]);
        const auto penalty = sfpi::vFloat(sfpi::dst_reg[32 * 7 + index]);
        sfpi::dst_reg[32 * 6 + index] = track + penalty;
    }
}

void scale_reward(uint32_t dt_bits) {
    const auto dt = constant(dt_bits);
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t index = band * 2;
        const auto value = sfpi::vFloat(sfpi::dst_reg[32 * 6 + index]);
        sfpi::dst_reg[32 * 6 + index] = value * dt;
    }
}

void track_gradient(uint32_t slot, uint32_t scale_bits) {
    const auto scale = constant(scale_bits);
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t index = band * 2;
        const auto upstream = sfpi::vFloat(sfpi::dst_reg[32 * 6 + index]);
        const auto exponent = sfpi::vFloat(sfpi::dst_reg[32 * slot + index]);
        const auto weighted = slot >= 4 ? upstream * 0.5f : upstream;
        const auto scaled = weighted * exponent;
        sfpi::dst_reg[32 * slot + index] = scaled * scale;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t in = 0, out = 16;
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t penalties = get_compile_time_arg_val(1);
    constexpr bool save = get_compile_time_arg_val(2);
    constexpr uint32_t inputs = reverse ? 7 : 6 + penalties;
    constexpr uint32_t outputs = reverse || save ? 7 : 1;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t dt = get_arg_val<uint32_t>(8);

    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t work = 0; work < count; ++work) {
        cb_wait_front(in, inputs);
        cb_reserve_back(out, outputs);
        tile_regs_acquire();
        if constexpr (reverse) {
            copy_tile(in, 0, 6);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::scale_reward, 0, VectorMode::None, dt)));
        }
        for (uint32_t term = 0; term < 6; ++term) {
            const uint32_t scale = get_arg_val<uint32_t>(2 + term);
            copy_tile(in, reverse ? term + 1 : term, term);
            if constexpr (reverse) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::track_gradient, 0, VectorMode::None, term, scale)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::track_term, 0, VectorMode::None, term, scale)));
            }
        }
        if constexpr (!reverse) {
            for (uint32_t i = 0; i < penalties; ++i) {
                copy_tile(in, 6 + i, 7);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::add_penalty, 0, VectorMode::None)));
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::scale_reward, 0, VectorMode::None, dt)));
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (reverse || save) {
            for (uint32_t i = 0; i < 6; ++i) {
                pack_tile(i, out);
            }
        }
        pack_tile(6, out);
        tile_regs_release();
        cb_push_back(out, outputs);
        cb_pop_front(in, inputs);
    }
}
