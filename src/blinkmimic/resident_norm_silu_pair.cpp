#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"

namespace {
constexpr uint32_t width = 16;
constexpr uint32_t scale_cb = 0, gamma_cb = 2, rstd_cb = 4, input_cb = 6, mean_cb = 7;
constexpr uint32_t dx_cb = 9, weighted_cb = 10, normalized_cb = 11;
constexpr uint32_t sums_cb = 13, exchange_cb = 14, own_cb = 15, preact_cb = 17, upstream_cb = 18;
}

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_sfpu/ckernel_sfpu_exp.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"

namespace ckernel::sfpu {
void silu_adjoint() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat z = sfpi::dst_reg[i];
        const sfpi::vFloat e = _sfpu_exp_fp32_accurate_(-sfpi::setsgn(z, 0));
        const sfpi::vFloat positive = sfpu_reciprocal<false>(1.0f + e);
        const sfpi::vFloat negative = e * positive;
        sfpi::vFloat s = positive;
        sfpi::vFloat t = negative;
        v_if(z < 0.0f) {
            s = negative;
            t = positive;
        }
        v_endif;
        const sfpi::vFloat g = sfpi::dst_reg[32 + i];
        sfpi::dst_reg[i] = g * (s * (1.0f + t * z));
    }
}

void finish_adjoint() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat dy = sfpi::dst_reg[i];
        const sfpi::vFloat xhat = sfpi::dst_reg[32 + i];
        const sfpi::vFloat s0 = sfpi::dst_reg[2 * 32 + i];
        const sfpi::vFloat s1 = sfpi::dst_reg[3 * 32 + i];
        const sfpi::vFloat rstd = sfpi::dst_reg[4 * 32 + i];
        sfpi::dst_reg[i] = ((dy - s0) - xhat * s1) * rstd;
    }
}
}
#endif

namespace {
void broadcast(uint32_t cb, uint32_t tile, uint32_t dst, BroadcastType type) {
    if (type == BroadcastType::COL) {
        unary_bcast_init<BroadcastType::COL>(cb);
        unary_bcast<BroadcastType::COL>(cb, tile, dst);
        unary_bcast_uninit<BroadcastType::COL>(cb);
    } else {
        unary_bcast_init<BroadcastType::ROW>(cb);
        unary_bcast<BroadcastType::ROW>(cb, tile, dst);
        unary_bcast_uninit<BroadcastType::ROW>(cb);
    }
}

void weight_tiles() {
    constexpr uint32_t activated_grad = 12, block = 2;
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t col = 0; col < width; col += block) {
        tile_regs_acquire();
        reconfig_data_format(input_cb, mean_cb);
        for (uint32_t i = 0; i < block; ++i) {
            sub_bcast_cols_init(input_cb, mean_cb);
            sub_tiles_bcast_cols(input_cb, mean_cb, col + i, 0, i);
            broadcast(rstd_cb, 0, i + 1, BroadcastType::COL);
            mul_binary_tile_init();
            mul_binary_tile(i, i + 1, i);
        }
        tile_regs_commit();
        pack_and_push_block(normalized_cb, block);

#ifdef PIPELINE_NORM_INPUT
        cb_wait_front(preact_cb, col + block);
        cb_wait_front(upstream_cb, col + block);
#endif
        tile_regs_acquire();
        reconfig_data_format(preact_cb, preact_cb);
        copy_init(preact_cb);
        for (uint32_t i = 0; i < block; ++i) {
            copy_tile(preact_cb, col + i, 2 * i);
            copy_tile(upstream_cb, col + i, 2 * i + 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::silu_adjoint, 2 * i, VectorMode::None)));
        }
        tile_regs_commit();
        cb_reserve_back(activated_grad, block);
        tile_regs_wait();
        pack_reconfig_data_format(activated_grad);
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(2 * i, activated_grad);
        }
        tile_regs_release();
        cb_push_back(activated_grad, block);
        cb_wait_front(activated_grad, block);
        tile_regs_acquire();
        reconfig_data_format(activated_grad, gamma_cb);
        mul_bcast_rows_init(activated_grad, gamma_cb);
        for (uint32_t i = 0; i < block; ++i) {
            mul_tiles_bcast_rows(activated_grad, gamma_cb, i, col + i, i);
        }
        tile_regs_commit();
        pack_and_push_block(weighted_cb, block);
        cb_pop_front(activated_grad, block);
    }
}

void local_sums() {
    cb_wait_front(weighted_cb, width);
    cb_wait_front(normalized_cb, width);
    tile_regs_acquire();
    reconfig_data_format(weighted_cb, weighted_cb);
    copy_init(weighted_cb);
    copy_tile(weighted_cb, 0, 0);
    for (uint32_t i = 1; i < width; ++i) {
        copy_tile(weighted_cb, i, 2);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
    }
    copy_tile(weighted_cb, 0, 1);
    copy_tile(normalized_cb, 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(1, 3, 1);
    for (uint32_t i = 1; i < width; ++i) {
        copy_tile(weighted_cb, i, 2);
        copy_tile(normalized_cb, i, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
    }
    tile_regs_commit();
    pack_and_push_block(sums_cb, 2);

    cb_wait_front(sums_cb, 2);
    tile_regs_acquire();
    reconfig_data_format(scale_cb, sums_cb);
    zero_dst_reg(0);
    zero_dst_reg(1);
    matmul_init(sums_cb, scale_cb);
    matmul_tiles(sums_cb, scale_cb, 0, 0, 0);
    matmul_tiles(sums_cb, scale_cb, 1, 0, 1);
    tile_regs_commit();
    pack_and_push_block(own_cb, 2);
    cb_pop_front(sums_cb, 2);
}

void combine_sums() {
    cb_wait_front(own_cb, 2);
    cb_wait_front(exchange_cb, 2);
    tile_regs_acquire();
    reconfig_data_format(own_cb, exchange_cb);
    add_init(own_cb, exchange_cb);
    add_tiles(own_cb, exchange_cb, 0, 0, 0);
    add_tiles(own_cb, exchange_cb, 1, 1, 1);
    tile_regs_commit();
    pack_and_push_block(sums_cb, 2);
    cb_pop_front(own_cb, 2);
    cb_pop_front(exchange_cb, 2);
}

void emit_dx() {
    cb_wait_front(sums_cb, 2);
    for (uint32_t i = 0; i < width; ++i) {
        tile_regs_acquire();
        reconfig_data_format(weighted_cb, weighted_cb);
        copy_init(weighted_cb);
        copy_tile(weighted_cb, i, 0);
        copy_tile(normalized_cb, i, 1);
        copy_tile(sums_cb, 0, 2);
        copy_tile(sums_cb, 1, 3);
        reconfig_data_format(rstd_cb, rstd_cb);
        broadcast(rstd_cb, 0, 4, BroadcastType::COL);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::finish_adjoint, 0, VectorMode::None)));
        tile_regs_commit();
        pack_and_push(0, dx_cb);
    }
    cb_pop_front(sums_cb, 2);
}
}

void kernel_main() {
    compute_kernel_hw_startup(input_cb, gamma_cb, dx_cb);
    cb_wait_front(scale_cb, 1);
    cb_wait_front(gamma_cb, width);
    cb_wait_front(rstd_cb, 1);
    cb_wait_front(input_cb, width);
    cb_wait_front(mean_cb, 1);
#ifndef PIPELINE_NORM_INPUT
    cb_wait_front(preact_cb, width);
    cb_wait_front(upstream_cb, width);
#endif
    weight_tiles();
    local_sums();
    combine_sums();
    emit_dx();
}
