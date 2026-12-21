#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
inline void motion_add() {
    for (uint32_t i = 0; i < 16; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
#pragma GCC unroll 3
            for (uint32_t component = 0; component < 3; ++component) {
                const uint32_t slot = lane + 32 * component;
                const sfpi::vFloat left = sfpi::dst_reg[slot];
                const sfpi::vFloat right = sfpi::dst_reg[slot + 96];
                sfpi::dst_reg[slot] = left + right;
            }
        }
        sfpi::dst_reg += 2;
    }
}

inline void motion_cross_add() {
    for (uint32_t i = 0; i < 16; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const sfpi::vFloat base = sfpi::dst_reg[lane];
            const sfpi::vFloat ay = sfpi::dst_reg[lane + 32];
            const sfpi::vFloat az = sfpi::dst_reg[lane + 64];
            const sfpi::vFloat by = sfpi::dst_reg[lane + 96];
            const sfpi::vFloat bz = sfpi::dst_reg[lane + 128];
            sfpi::dst_reg[lane] = base + (ay * bz - az * by);
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

namespace {
constexpr uint32_t input_index = 0;
constexpr uint32_t output_index = 16;

void add_vectors(uint32_t left, uint32_t right) {
    tile_regs_acquire();
    for (uint32_t i = 0; i < 3; ++i) {
        copy_tile(input_index, left + i, i);
        copy_tile(input_index, right + i, 3 + i);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::motion_add, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 3; ++i) {
        pack_tile(i, output_index);
    }
    tile_regs_release();
}

void cross_add_vectors(uint32_t base, uint32_t left, uint32_t right) {
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t y = (i + 1) % 3;
        const uint32_t z = (i + 2) % 3;
        tile_regs_acquire();
        copy_tile(input_index, base + i, 0);
        copy_tile(input_index, left + y, 1);
        copy_tile(input_index, left + z, 2);
        copy_tile(input_index, right + y, 3);
        copy_tile(input_index, right + z, 4);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::motion_cross_add, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, output_index);
        tile_regs_release();
    }
}
}

void kernel_main() {
    constexpr bool backward = get_compile_time_arg_val(0);
    constexpr uint32_t output_count = backward ? 6 : 9;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(input_index);
    CircularBuffer output(output_index);
    compute_kernel_hw_startup(input_index, output_index);
    copy_init(input_index);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    for (uint32_t tile = 0; tile < count; ++tile) {
        input.wait_front(15);
        output.reserve_back(output_count);
        if constexpr (backward) {
            // [dP, dV, dW, offset, parent angular velocity]
            cross_add_vectors(0, 3, 12);
            cross_add_vectors(6, 9, 3);
        } else {
            // [parent position, parent velocity, parent angular velocity, offset, angular delta]
            add_vectors(0, 9);
            cross_add_vectors(3, 6, 9);
            add_vectors(6, 12);
        }
        output.push_back(output_count);
        input.pop_front(15);
    }
}
