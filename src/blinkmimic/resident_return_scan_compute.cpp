#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <bool Prefix, bool Backward, bool Critic>
inline void return_face(uint32_t gamma_bits, uint32_t lambda_bits, uint32_t mix_bits) {
    const sfpi::vFloat gamma = sfpi::as<sfpi::vFloat>(sfpi::vUInt(gamma_bits));
    const sfpi::vFloat lambda = sfpi::as<sfpi::vFloat>(sfpi::vUInt(lambda_bits));
    const sfpi::vFloat mix = sfpi::as<sfpi::vFloat>(sfpi::vUInt(mix_bits));
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const sfpi::vFloat survival = sfpi::dst_reg[lane + 32];
            const sfpi::vFloat weighted_survival = survival * gamma;
            if constexpr (Prefix) {
                const sfpi::vFloat weight = sfpi::dst_reg[lane];
                sfpi::dst_reg[lane] = weight * weighted_survival;
            } else {
                const sfpi::vFloat reward = sfpi::dst_reg[lane];
                const sfpi::vFloat tail = sfpi::dst_reg[lane + 64];
                if constexpr (Critic) {
                    const sfpi::vFloat next_value = sfpi::dst_reg[lane + 96];
                    const sfpi::vFloat blended = tail * lambda + next_value * mix;
                    sfpi::dst_reg[lane] = reward + weighted_survival * blended;
                } else {
                    sfpi::dst_reg[lane] = reward + weighted_survival * tail;
                    if constexpr (Backward) {
                        const sfpi::vFloat weight = sfpi::dst_reg[lane + 96];
                        sfpi::dst_reg[lane + 32] = weight * (gamma * tail);
                    }
                }
            }
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr uint32_t horizon = get_compile_time_arg_val(1);
    constexpr bool backward = mode == 1;
    constexpr bool critic = mode == 2;
    constexpr uint32_t first = backward ? 2 : 1;
    constexpr uint32_t stride = critic ? 3 : 2;
    constexpr uint32_t input_count = first + stride * horizon;
    constexpr uint32_t in = 0;
    constexpr uint32_t carry = 8;
    constexpr uint32_t tape = 9;
    constexpr uint32_t out = 16;
    constexpr uint32_t survival_out = 17;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t gamma = get_arg_val<uint32_t>(1);
    const uint32_t lambda = get_arg_val<uint32_t>(2);
    const uint32_t mix = get_arg_val<uint32_t>(3);
    CircularBuffer input(in);
    CircularBuffer state(carry);
    CircularBuffer prefix(tape);
    CircularBuffer output(out);
    CircularBuffer survival_output(survival_out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    for (uint32_t work = 0; work < count; ++work) {
        input.wait_front(input_count);
        if constexpr (backward) {
            prefix.reserve_back(horizon);
            for (uint32_t t = 0; t < horizon; ++t) {
                state.reserve_back(1);
                if (t > 0) {
                    state.wait_front(1);
                }
                tile_regs_acquire();
                if (t == 0) {
                    copy_tile(in, 1, 0);
                } else {
                    copy_tile(carry, 0, 0);
                }
                copy_tile(in, first + stride * t + 1, 1);
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    ckernel::sfpu::return_face<true, true, false>, 0, VectorMode::RC_custom, gamma, lambda, mix)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, tape);
                pack_tile(0, carry);
                tile_regs_release();
                state.push_back(1);
                if (t > 0) {
                    state.pop_front(1);
                }
            }
            state.pop_front(1);
            prefix.push_back(horizon);
            prefix.wait_front(horizon);
            output.reserve_back(1);
            tile_regs_acquire();
            copy_tile(tape, horizon - 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out);
            tile_regs_release();
            output.push_back(1);
        }

        for (uint32_t t = horizon; t-- > 0;) {
            const bool first_step = t + 1 == horizon;
            const bool has_next = t != 0;
            if (has_next) {
                state.reserve_back(1);
            }
            if (!first_step) {
                state.wait_front(1);
            }
            const bool emit_output = backward || critic || !has_next;
            if (emit_output) {
                output.reserve_back(1);
            }
            if constexpr (backward) {
                survival_output.reserve_back(1);
            }
            tile_regs_acquire();
            copy_tile(in, first + stride * t, 0);
            copy_tile(in, first + stride * t + 1, 1);
            if (first_step) {
                copy_tile(in, 0, 2);
            } else {
                copy_tile(carry, 0, 2);
            }
            if constexpr (backward) {
                if (t == 0) {
                    copy_tile(in, 1, 3);
                } else {
                    copy_tile(tape, t - 1, 3);
                }
            }
            if constexpr (critic) {
                copy_tile(in, first + stride * t + 2, 3);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::return_face<false, backward, critic>, 0, VectorMode::RC_custom, gamma, lambda, mix)));
            tile_regs_commit();
            tile_regs_wait();
            if (has_next) {
                pack_tile(0, carry);
            }
            if constexpr (backward) {
                pack_tile(3, out);
                pack_tile(1, survival_out);
            } else if (emit_output) {
                pack_tile(0, out);
            }
            tile_regs_release();
            if (has_next) {
                state.push_back(1);
            }
            if (!first_step) {
                state.pop_front(1);
            }
            if (emit_output) {
                output.push_back(1);
            }
            if constexpr (backward) {
                survival_output.push_back(1);
            }
        }
        if constexpr (backward) {
            prefix.pop_front(horizon);
        }
        input.pop_front(input_count);
    }
}
