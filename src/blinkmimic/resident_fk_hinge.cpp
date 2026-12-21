#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <bool Backward>
inline void hinge_components() {
    for (uint32_t i = 0; i < 16; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            if constexpr (Backward) {
                const sfpi::vFloat positive = sfpi::dst_reg[lane];
                const sfpi::vFloat negative = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat diagonal0 = sfpi::dst_reg[lane + 64];
                const sfpi::vFloat diagonal1 = sfpi::dst_reg[lane + 96];
                sfpi::dst_reg[lane] = positive - negative;
                sfpi::dst_reg[lane + 32] = diagonal0 + diagonal1;
            } else {
                const sfpi::vFloat sine = sfpi::dst_reg[lane];
                sfpi::dst_reg[lane + 64] = -sine;
                sfpi::dst_reg[lane + 96] = sfpi::vFloat(1.0f);
                sfpi::dst_reg[lane + 128] = sfpi::vFloat(0.0f);
            }
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

void kernel_main() {
    constexpr bool backward = get_compile_time_arg_val(0);
    constexpr uint32_t pages_per_body = get_compile_time_arg_val(1);
    constexpr uint32_t input_count = backward ? 9 : 2;
    constexpr uint32_t output_count = backward ? 2 : 9;
    constexpr uint32_t positive_index[] = {7, 2, 3};
    constexpr uint32_t negative_index[] = {5, 6, 1};
    constexpr uint32_t input_cb = 0;
    constexpr uint32_t output_cb = 16;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    CircularBuffer input(input_cb);
    CircularBuffer output(output_cb);
    compute_kernel_hw_startup(input_cb, output_cb);
    copy_init(input_cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    for (uint32_t tile = start; tile < start + count; ++tile) {
        const uint32_t body = tile / pages_per_body;
        const uint32_t axis = get_arg_val<uint32_t>(2 + body);
        const uint32_t positive = positive_index[axis];
        const uint32_t negative = negative_index[axis];
        input.wait_front(input_count);
        output.reserve_back(output_count);
        tile_regs_acquire();
        if constexpr (backward) {
            copy_tile(input_cb, positive, 0);
            copy_tile(input_cb, negative, 1);
            copy_tile(input_cb, 4 * ((axis + 1) % 3), 2);
            copy_tile(input_cb, 4 * ((axis + 2) % 3), 3);
        } else {
            copy_tile(input_cb, 0, 0);
            copy_tile(input_cb, 1, 1);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::hinge_components<backward>, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (backward) {
            pack_tile(0, output_cb);
            pack_tile(1, output_cb);
        } else {
            for (uint32_t cell = 0; cell < 9; ++cell) {
                uint32_t slot = 4;
                if (cell == positive) {
                    slot = 0;
                } else if (cell == negative) {
                    slot = 2;
                } else if (cell % 4 == 0) {
                    slot = cell / 4 == axis ? 3 : 1;
                }
                pack_tile(slot, output_cb);
            }
        }
        tile_regs_release();
        output.push_back(output_count);
        input.pop_front(input_count);
    }
}
