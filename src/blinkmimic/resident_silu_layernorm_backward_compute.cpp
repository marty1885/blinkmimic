#include <limits>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reduce.h"

// Reuse the stock full-row LayerNorm math with a fused SiLU input and compact parameter gradients.
#define EVERYTHING_FITS_IN_L1 1
#define COMPUTE_GRAD_INPUT 1
#define COMPUTE_GRAD_GAMMA 1
#define kernel_main stock_layernorm_backward
#include "tt-train/sources/ttml/metal/ops/layernorm_bw/device/kernels/compute/layernorm_bw_kernel.cpp"
#undef kernel_main

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void silu_adjoint_fp32_dest() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 32; ++i) {
        const vFloat magnitude = abs(vFloat(dst_reg[i]));
        // Compute exp(-|x|) in FP32 for the normalized activation range.
        const vFloat t = -magnitude * 1.4426950216293335f;
        const vFloat integer = t + 12582912.0f;
        const vInt exponent = as<vInt>(integer) - 1262485504;
        const vFloat fraction = t - (integer - 12582912.0f);
        vFloat e = 0.00958237424492836f;
        e = e * fraction + 0.05590646713972092f;
        e = e * fraction + 0.24024108052253723f;
        e = e * fraction + 0.6931241750717163f;
        e = e * fraction + 1.0f;
        e = setexp(e, exexp(e, ExponentMode::Biased) + exponent);

        const vFloat denom = e + 1.0f;
        vFloat p = denom * -0.5f + 1.4571068286895752f;
        p = p * (-denom * p + 2.0f);
        p = p * (-denom * p + 2.0f);
        p = p * (-denom * p + 2.0f);
        v_if(e < 2.9802322387695312e-08f) { p = 1.0f; } v_endif;
        const vFloat n = e * p;
        const vFloat x = dst_reg[i];
        auto sigmoid = p;
        auto complement = n;
        v_if(x < 0.0f) {
            sigmoid = n;
            complement = p;
        } v_endif;
        auto derivative = sigmoid * (1.0f + complement * x);
        v_if(x < -32.0f) { derivative = 0.0f; }
        v_elseif(x > 32.0f) { derivative = 1.0f; } v_endif;
        auto result = vFloat(dst_reg[32 + i]) * derivative;
        v_if(exexp(x, ExponentMode::Biased) == 255) {
            result = std::numeric_limits<float>::quiet_NaN();
        } v_endif;
        const vFloat rounded = convert<vFloat16b>(result, RoundMode::Nearest);
        dst_reg[i] = rounded;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t preactivation = 17, upstream = 18;
constexpr uint32_t dgamma_partial = 19, dbeta_partial = 20;

void compute_silu_adjoint() {
    constexpr uint32_t block = 4;
    reconfig_data_format(preactivation, preactivation);
    copy_init(preactivation);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t col = 0; col < Wt; col += block) {
        cb_wait_front(preactivation, block);
        cb_wait_front(upstream, block);
        for (uint32_t i = 0; i < block; ++i) {
            tile_regs_acquire();
            copy_tile(preactivation, i, 0);
            copy_tile(upstream, i, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::silu_adjoint_fp32_dest, 0, VectorMode::None)));
            tile_regs_commit();
            pack_and_push(0, cb_dL_out_idx);
        }
        cb_pop_front(preactivation, block);
        cb_pop_front(upstream, block);
    }
}

void broadcast_column(uint32_t input, uint32_t output) {
    cb_wait_front(input, 1);
    tile_regs_acquire();
    reconfig_data_format(input, input);
    compute_kernel_hw_startup(input, input);
    unary_bcast_init<BroadcastType::COL>(input);
    unary_bcast<BroadcastType::COL>(input, 0, 0);

    tile_regs_commit();
    pack_and_push(0, output);
    cb_pop_front(input, 1);
    cb_wait_front(output, 1);
}

void reduce_parameters(uint32_t col, uint32_t count) {
    // Round dgamma components to BF16 at the same boundary as TTML's unfused backward.
    tile_regs_acquire();
    reconfig_data_format(cb_dL_out_idx, cb_x_hat_idx);
    for (uint32_t i = 0; i < count; ++i) {
        zero_dst_reg(i);
        compute_dgamma_components(col + i, i, col + i);
    }
    tile_regs_commit();
    pack_and_push_block(cb_dgamma_components, block_size);
    cb_wait_front(cb_dgamma_components, block_size);

    const auto reduce_block = [count](uint32_t input, uint32_t start, uint32_t output) {
        constexpr uint32_t unit_scale = 21;
        tile_regs_acquire();
        reconfig_data_format(input, unit_scale);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(input, unit_scale, output);
        for (uint32_t i = 0; i < count; ++i) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(input, unit_scale, start + i, 0, i);
        }
        tile_regs_commit();
        pack_and_push_block(output, block_size);
        reduce_uninit(input);
    };
    reduce_block(cb_dgamma_components, 0, dgamma_partial);
    reduce_block(cb_dL_out_idx, col, dbeta_partial);
    cb_pop_front(cb_dgamma_components, block_size);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(preactivation, upstream, cb_dL_out_idx);
    compute_silu_adjoint();
    broadcast_column(cb_rstd_idx, cb_rstd_bcast_idx);
    broadcast_column(cb_mean_idx, cb_mean_bcast_idx);
    cb_wait_front(cb_input_idx, Wt);
    compute_x_hat_preprocessing(Wt);
    cb_wait_front(cb_x_hat_idx, closest_to_Wt_multiple_of_block_size);
    cb_wait_front(cb_dL_out_idx, Wt);
    cb_wait_front(cb_gamma_idx, Wt);
    cb_wait_front(cb_scaler_idx, 1);
    cb_wait_front(21, 1);
    compute_dy_gamma_sum(0);
    cb_wait_front(cb_scaled_dy_gamma_sum_idx, 1);
    compute_dy_gamma_xnorm_sum(0);
    cb_wait_front(cb_scaled_dy_gamma_xnorm_sum_idx, 1);

    for (uint32_t col = 0; col < Wt; col += block_size) {
        const uint32_t count = std::min(block_size, Wt - col);
        tile_regs_acquire();
        for (uint32_t i = 0; i < count; ++i) {
            compute_dx(col + i, i, col + i);
        }
        tile_regs_commit();
        pack_and_push_block(cb_dx_idx, block_size);
        reduce_parameters(col, count);
    }
}
