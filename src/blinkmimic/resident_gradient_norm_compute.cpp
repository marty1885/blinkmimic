#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void clear_padding(uint32_t rows, uint32_t cols) {
    const sfpi::vInt row_in_band = sfpi::vConstTileId >> 4;
    const sfpi::vInt pair = (sfpi::vConstTileId >> 1) & 7;
    const sfpi::vInt col_in_face = pair + pair;
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t band = 0; band < 4; ++band) {
            const sfpi::vInt row = row_in_band + static_cast<int32_t>(16 * (face / 2) + 4 * band);
            for (uint32_t parity = 0; parity < 2; ++parity) {
                const sfpi::vInt col = col_in_face + static_cast<int32_t>(16 * (face % 2) + parity);
                const uint32_t index = face * 8 + band * 2 + parity;
                v_if(row >= static_cast<int32_t>(rows) || col >= static_cast<int32_t>(cols)) {
                    sfpi::dst_reg[index] = sfpi::vFloat(0.0f);
                }
                v_endif;
            }
        }
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t in = 0, out = 16;
    constexpr uint32_t block = 8;
    constexpr bool mixed = get_compile_time_arg_val(0);
    const uint32_t segments = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, out);

    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, 0.0f);
    copy_init(in);
    uint32_t source = in;
    for (uint32_t segment = 0; segment < segments; ++segment) {
        const uint32_t at = 1 + 7 * segment;
        const uint32_t begin = get_arg_val<uint32_t>(at);
        const uint32_t tiles = get_arg_val<uint32_t>(at + 1);
        const uint32_t width = get_arg_val<uint32_t>(at + 2);
        const uint32_t height = get_arg_val<uint32_t>(at + 3);
        const uint32_t last_rows = get_arg_val<uint32_t>(at + 4);
        const uint32_t last_cols = get_arg_val<uint32_t>(at + 5);
        if constexpr (mixed) {
            const uint32_t next = get_arg_val<uint32_t>(at + 6) ? 2 : in;
            if (next != source) {
                reconfig_data_format(next, next);
                copy_init(next);
                source = next;
            }
        }
        for (uint32_t first = 0; first < tiles; first += block) {
            const uint32_t count = tiles - first < block ? tiles - first : block;
            cb_wait_front(source, block);
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t tile = begin + first + k;
                const uint32_t rows = tile / width + 1 == height ? last_rows : 32;
                const uint32_t cols = tile % width + 1 == width ? last_cols : 32;
                copy_tile(source, k, 1);
                if (rows != 32 || cols != 32) {
                    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::clear_padding, 1, VectorMode::None, rows, cols)));
                }
                mul_binary_tile_init();
                mul_binary_tile(1, 1, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            cb_pop_front(source, block);
        }
    }
    cb_reserve_back(out, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
}
