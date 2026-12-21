#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
constexpr auto bits = sfpi::DataLayout::U32;

sfpi_inline sfpi::vUInt column_vector(int32_t face, uint32_t parity, uint32_t band, uint32_t pages) {
    if (face < 0 || face >= static_cast<int32_t>(2 * pages)) {
        return sfpi::vUInt(0u);
    }
    return sfpi::dst_reg[(face / 2) * 32 + (face % 2) * 8 + parity + 2 * band].mode<bits>();
}

void clear_destination() {
    for (uint32_t i = 0; i < 16; ++i) {
        sfpi::dst_reg[64 + i].mode<bits>() = sfpi::vUInt(0u);
    }
}

void append_field(uint32_t local_bits, uint32_t lower, uint32_t upper, uint32_t pages) {
    const int32_t local = static_cast<int32_t>(local_bits);
    for (uint32_t vector = 0; vector < 4; ++vector) {
        const uint32_t first = (vector / 2) * 16 + vector % 2;
        if (first >= upper || first + 14 < lower) {
            continue;
        }
        const int32_t src = local + static_cast<int32_t>(first);
        const int32_t face = src >= 0 ? src / 16 : (src - 15) / 16;
        const uint32_t column = src - face * 16;
        const uint32_t lane = column / 2, parity = column % 2;
        const uint32_t dest = 64 + (vector / 2) * 8 + vector % 2;
        for (uint32_t band = 0; band < 4; ++band) {
            auto value = column_vector(face, parity, band, pages);
            if (lane != 0) {
                auto next = column_vector(face + 1, parity, band, pages);
                for (uint32_t r = lane; r < 8; ++r) {
                    value = sfpi::subvec_shflror1(value);
                    next = sfpi::subvec_shflror1(next);
                }
                const sfpi::vInt id = (sfpi::vConstTileId >> 1) & 7;
                v_if(id >= static_cast<int32_t>(8 - lane)) { value = next; } v_endif;
            }
            const sfpi::vInt id = (sfpi::vConstTileId >> 1) & 7;
            const sfpi::vInt feature = id + id + static_cast<int32_t>(first);
            sfpi::vUInt joined = sfpi::dst_reg[dest + 2 * band].mode<bits>();
            v_if(feature >= static_cast<int32_t>(lower) && feature < static_cast<int32_t>(upper)) {
                joined = value;
            } v_endif;
            sfpi::dst_reg[dest + 2 * band].mode<bits>() = joined;
        }
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t in = 0, out = 16;
    constexpr uint32_t fields = get_compile_time_arg_val(0);
    constexpr uint32_t input_pages = get_compile_time_arg_val(1);
    constexpr uint32_t output_pages = get_compile_time_arg_val(2);
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t work = 0; work < count; ++work) {
        input.wait_front(input_pages);
        output.reserve_back(output_pages);
        for (uint32_t page = 0; page < output_pages; ++page) {
            const int32_t column = page * 32;
            int32_t begin = 0;
            uint32_t tile = 0;
            tile_regs_acquire();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::clear_destination, 0, VectorMode::None)));
            for (uint32_t i = 0; i < fields; ++i) {
                const int32_t width = get_arg_val<uint32_t>(1 + i);
                const uint32_t tiles = (width + 31) / 32;
                const int32_t rel = column - begin;
                if (rel < width && rel > -32) {
                    const uint32_t first = rel >= 0 ? rel / 32 : 0;
                    const uint32_t pages = tiles - first >= 2 ? 2 : 1;
                    copy_tile(in, tile + first, 0);
                    if (pages == 2) {
                        copy_tile(in, tile + first + 1, 1);
                    }
                    const uint32_t lower = rel > 0 ? 0 : -rel;
                    const uint32_t upper = width - rel < 32 ? width - rel : 32;
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::append_field, 0, VectorMode::None, rel - 32 * first, lower, upper, pages)));
                }
                begin += width;
                tile += tiles;
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, out);
            tile_regs_release();
        }
        output.push_back(output_pages);
        input.pop_front(input_pages);
    }
}
