#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"

namespace {
constexpr uint32_t width = 16;
constexpr uint32_t scale = 0, gamma = 2, beta = 3, rstd = 4, x = 6, mean = 7;
constexpr uint32_t output = 9, scratch = 13, exchange = 14, own = 15, preact = 17;

void partial_moments() {
    tile_regs_acquire();
    copy_init(x);
    copy_tile(x, 0, 0);
    for (uint32_t i = 1; i < width; ++i) {
        copy_tile(x, i, 2);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
    }
    zero_dst_reg(1);
    mul_init(x, x);
    for (uint32_t i = 0; i < width; ++i) {
        mul_tiles(x, x, i, i, 1);
    }
    tile_regs_commit();
    pack_and_push_block(scratch, 2);

    cb_wait_front(scratch, 2);
    tile_regs_acquire();
    reconfig_data_format(scale, scratch);
    matmul_init(scratch, scale);
    matmul_tiles(scratch, scale, 0, 0, 0);
    matmul_tiles(scratch, scale, 1, 0, 1);
    tile_regs_commit();
    pack_and_push_block(own, 2);
    cb_pop_front(scratch, 2);
}
}

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void variance() {
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat mean = sfpi::dst_reg[i];
        const sfpi::vFloat mean_square = sfpi::dst_reg[32 + i];
        sfpi::vFloat variance = mean_square - mean * mean;
        v_if(variance < 0.0f) { variance = 0.0f; }
        v_endif;
        sfpi::dst_reg[32 + i] = variance + 1.0e-5f;
    }
}

}
#endif

namespace {
void statistics() {
    cb_wait_front(own, 2);
    cb_wait_front(exchange, 2);
    tile_regs_acquire();
    reconfig_data_format(own, exchange);
    add_init(own, exchange);
    add_tiles(own, exchange, 0, 0, 0);
    add_tiles(own, exchange, 1, 1, 1);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::variance, 0, VectorMode::None)));
    rsqrt_tile_init();
    rsqrt_tile(1);
    tile_regs_commit();
    pack_and_push_two_tiles(0, mean, 1, rstd);
    cb_pop_front(own, 2);
    cb_pop_front(exchange, 2);
}

void activate() {
    constexpr uint32_t norm = 11, scaled = 12;
    constexpr uint32_t block = 4;
    cb_wait_front(mean, 1);
    cb_wait_front(rstd, 1);
    reconfig_data_format(x, x);
    for (uint32_t col = 0; col < width; col += block) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            sub_init(x, mean);
            sub_tiles(x, mean, col + i, 0, i);
            copy_init(rstd);
            copy_tile(rstd, 0, i + 1);
            mul_binary_tile_init();
            mul_binary_tile(i, i + 1, i);
        }
        tile_regs_commit();
        pack_and_push_block(norm, block);
        cb_wait_front(norm, block);
        tile_regs_acquire();
        mul_bcast_rows_init(norm, gamma);
        for (uint32_t i = 0; i < block; ++i) {
            mul_tiles_bcast_rows(norm, gamma, i, col + i, i);
        }
        tile_regs_commit();
        pack_and_push_block(scaled, block);
        cb_pop_front(norm, block);
        cb_wait_front(scaled, block);
        tile_regs_acquire();
        add_bcast_rows_init(scaled, beta);
        for (uint32_t i = 0; i < block; ++i) {
            add_tiles_bcast_rows(scaled, beta, i, col + i, i);
        }
        tile_regs_commit();
        cb_reserve_back(preact, block);
        cb_reserve_back(output, block);
        tile_regs_wait();
        pack_reconfig_data_format(preact);
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(i, preact);
        }
        silu_tile_init_pack();
        pack_reconfig_data_format(output);
        for (uint32_t i = 0; i < block; ++i) {
            silu_tile_pack(i);
            pack_tile(i, output);
        }
        tile_regs_release();
        cb_push_back(preact, block);
        cb_push_back(output, block);
        cb_pop_front(scaled, block);
    }
}
}

void kernel_main() {
    compute_kernel_hw_startup(x, gamma, output);
    cb_wait_front(x, width);
    cb_wait_front(scale, 1);
    cb_wait_front(gamma, width);
    cb_wait_front(beta, width);
    partial_moments();
    statistics();
    activate();
}
