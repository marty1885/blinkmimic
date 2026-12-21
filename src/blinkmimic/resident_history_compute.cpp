#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
constexpr auto raw16 = get_compile_time_arg_val(1) ? sfpi::DataLayout::U32 : sfpi::DataLayout::U16;

sfpi_inline sfpi::vUInt get_vector(uint32_t face, uint32_t parity, uint32_t band) {
    return sfpi::dst_reg[32 * (face / 2) + 8 * (face % 2) + 2 * band + parity].mode<raw16>();
}

template <bool Merge>
void assemble(uint32_t offset, uint32_t lower, uint32_t upper) {
    for (uint32_t face = 0; face < 2; ++face) {
        for (uint32_t parity = 0; parity < 2; ++parity) {
            const uint32_t col = 16 * face + parity;
            const uint32_t start = offset + col;
            const uint32_t lane = (start % 16) / 2;
            const uint32_t src_face = start / 16;
            const uint32_t src_parity = start % 2;
            for (uint32_t band = 0; band < 4; ++band) {
                const uint32_t dest = 4 * 32 + face * 8 + 2 * band + parity;
                auto value = get_vector(src_face, src_parity, band);
                if (lane != 0) {
                    auto next = get_vector(src_face + 1, src_parity, band);
                    for (uint32_t r = lane; r < 8; ++r) {
                        value = sfpi::subvec_shflror1(value);
                        next = sfpi::subvec_shflror1(next);
                    }
                    const sfpi::vInt id = (sfpi::vConstTileId >> 1) & 7;
                    v_if(id >= static_cast<int32_t>(8 - lane)) { value = next; } v_endif;
                }
                const sfpi::vInt id = (sfpi::vConstTileId >> 1) & 7;
                const sfpi::vInt feature = id + id + static_cast<int32_t>(col);
                if constexpr (Merge) {
                    sfpi::vUInt result = sfpi::dst_reg[dest].mode<raw16>();
                    v_if(feature >= static_cast<int32_t>(lower)) { result = value; } v_endif;
                    sfpi::dst_reg[dest].mode<raw16>() = result;
                } else {
                    v_if(feature >= static_cast<int32_t>(upper)) { value = sfpi::vUInt(0u); } v_endif;
                    sfpi::dst_reg[dest].mode<raw16>() = value;
                }
            }
        }
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0, out = 16;

void forward() {
    tile_regs_acquire();
    copy_tile(in, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();

    for (uint32_t tile = 1; tile < 32; ++tile) {
        const uint32_t relative = (tile - 1) * 32;
        const uint32_t item = relative / 99;
        const uint32_t col = relative % 99;
        const uint32_t input = 1 + item * 4 + col / 32;
        const uint32_t remaining = 99 - col;
        tile_regs_acquire();
        copy_tile(in, input, 0);
        copy_tile(in, col / 32 < 3 ? input + 1 : input, 1);
        if (remaining < 32 && item < 9) {
            copy_tile(in, 1 + (item + 1) * 4, 2);
            copy_tile(in, 1 + (item + 1) * 4, 3);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::assemble<false>, 0, VectorMode::None, col % 32, 0, remaining)));
        if (remaining < 32 && item < 9) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::assemble<true>, 0, VectorMode::None, 64 - remaining, remaining, 32)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(4, out);
        tile_regs_release();
    }
}

void backward() {
    tile_regs_acquire();
    copy_tile(in, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    for (uint32_t item = 0; item < 10; ++item) {
        const uint32_t start = 32 + 99 * item;
        for (uint32_t t = 0; t < 4; ++t) {
            const uint32_t page = start / 32 + t;
            tile_regs_acquire();
            copy_tile(in, page, 0);
            copy_tile(in, page < 31 ? page + 1 : page, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::assemble<false>, 0, VectorMode::None, start % 32, 0, t < 3 ? 32 : 3)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(4, out);
            tile_regs_release();
        }
    }
}
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr auto in_size = reverse ? 32 : 41;
    constexpr auto out_size = reverse ? 41 : 32;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t work = 0; work < count; ++work) {
        input.wait_front(in_size);
        output.reserve_back(out_size);
        if constexpr (reverse) {
            backward();
        } else {
            forward();
        }
        output.push_back(out_size);
        input.pop_front(in_size);
    }
}
