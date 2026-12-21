#include "api/compute/common.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/compute_kernel_api.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <uint32_t Vectors, bool Reverse, bool Negative>
void rotate_pair() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat c = dst_reg[i];
        const vFloat s = dst_reg[32 + i];
        const vFloat x = dst_reg[64 + i];
        const vFloat y = dst_reg[96 + i];
        const auto sign = (Negative ^ Reverse) ? -s : s;
        dst_reg[128 + i] = c * x - sign * y;
        dst_reg[160 + i] = sign * x + c * y;
    }
}

template <uint32_t Vectors, bool First>
void angle_products() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < Vectors; ++i) {
        const vFloat x = dst_reg[i];
        const vFloat y = dst_reg[32 + i];
        const vFloat gx = dst_reg[64 + i];
        const vFloat gy = dst_reg[96 + i];
        if constexpr (First) {
            dst_reg[128 + i] = gx * x;
            dst_reg[160 + i] = gy * y;
            dst_reg[192 + i] = gy * x;
            dst_reg[224 + i] = gx * y;
        } else {
            dst_reg[128 + i] = gx * x + vFloat(dst_reg[128 + i]);
            dst_reg[160 + i] = gy * y + vFloat(dst_reg[160 + i]);
            dst_reg[192 + i] = gy * x + vFloat(dst_reg[192 + i]);
            dst_reg[224 + i] = gx * y + vFloat(dst_reg[224 + i]);
        }
    }
}

template <uint32_t Vectors, bool Negative>
void finish_angles() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (uint32_t i = 0; i < Vectors; ++i) {
        dst_reg[i] = vFloat(dst_reg[128 + i]) + vFloat(dst_reg[160 + i]);
        const auto ds = vFloat(dst_reg[192 + i]) - vFloat(dst_reg[224 + i]);
        dst_reg[32 + i] = Negative ? -ds : ds;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t pairs = get_compile_time_arg_val(1);
    constexpr uint32_t vectors = get_compile_time_arg_val(2) ? 8 : 32;
    constexpr bool negative = get_compile_time_arg_val(3);
    constexpr uint32_t input = 0, output = 16, source_fields = 2 + 2 * pairs;
    constexpr uint32_t input_count = source_fields + (reverse ? 2 * pairs : 0);
    constexpr uint32_t output_count = 2 * pairs + (reverse ? 2 : 0);
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(input, output);
    copy_init(input);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t work = 0; work < count; ++work) {
        cb_wait_front(input, input_count);
        cb_reserve_back(output, output_count);
        for (uint32_t column = 0; column < pairs; ++column) {
            tile_regs_acquire();
            copy_tile(input, 0, 0);
            copy_tile(input, 1, 1);
            copy_tile(input, reverse ? source_fields + 2 * column : 2 + column, 2);
            copy_tile(input, reverse ? source_fields + 2 * column + 1 : 2 + pairs + column, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::rotate_pair<vectors, reverse, negative>, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(4, output, 2 * column);
            pack_tile<true>(5, output, 2 * column + 1);
            tile_regs_release();
        }
        if constexpr (reverse) {
            tile_regs_acquire();
            for (uint32_t col = 0; col < pairs; ++col) {
                copy_tile(input, 2 + col, 0);
                copy_tile(input, 2 + pairs + col, 1);
                copy_tile(input, source_fields + 2 * col, 2);
                copy_tile(input, source_fields + 2 * col + 1, 3);
                if (col == 0) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::angle_products<vectors, true>, 0, VectorMode::None)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::angle_products<vectors, false>, 0, VectorMode::None)));
                }
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::finish_angles<vectors, negative>, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, output, 2 * pairs);
            pack_tile<true>(1, output, 2 * pairs + 1);
            tile_regs_release();
        }
        cb_push_back(output, output_count);
        cb_pop_front(input, input_count);
    }
}
