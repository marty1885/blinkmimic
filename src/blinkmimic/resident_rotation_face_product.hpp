#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <uint32_t Destination>
inline void rotation_face_dot() {
    // The top-left face is the entire work item in the face-sharded route.
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const sfpi::vFloat a0 = sfpi::dst_reg[lane];
            const sfpi::vFloat a1 = sfpi::dst_reg[lane + 32];
            const sfpi::vFloat a2 = sfpi::dst_reg[lane + 64];
            const sfpi::vFloat b0 = sfpi::dst_reg[lane + 96];
            const sfpi::vFloat b1 = sfpi::dst_reg[lane + 128];
            const sfpi::vFloat b2 = sfpi::dst_reg[lane + 160];
            sfpi::vFloat acc = a0 * b0;
            const sfpi::vFloat middle = a1 * b1;
            acc = acc + middle;
            const sfpi::vFloat last = a2 * b2;
            sfpi::dst_reg[lane + 32 * Destination] = acc + last;
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

namespace resident_rotation {
template <uint32_t Column, uint32_t KStride, uint32_t ColStride, uint32_t Destination>
inline void dot_column(uint32_t cb, uint32_t offset) {
    copy_tile(cb, offset + Column * ColStride, 3);
    copy_tile(cb, offset + Column * ColStride + KStride, 4);
    copy_tile(cb, offset + Column * ColStride + 2 * KStride, 5);
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::rotation_face_dot<Destination>, 0, VectorMode::RC_custom)));
}

template <uint32_t ARowStride, uint32_t AKStride, uint32_t BKStride, uint32_t BColStride, bool Accumulate = false>
inline void pack_face_product(uint32_t lhs, uint32_t lhs_offset, uint32_t rhs, uint32_t rhs_offset,
                              uint32_t output, uint32_t carry_offset = 0, uint32_t carry_mask = 0) {
    uint32_t carry_index = carry_offset;
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t row = 0; row < 3; ++row) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 3; ++k) {
            copy_tile(lhs, lhs_offset + row * ARowStride + k * AKStride, k);
        }
        // Write the last column to slot 5 after it has consumed that operand.
        dot_column<0, BKStride, BColStride, 7>(rhs, rhs_offset);
        dot_column<1, BKStride, BColStride, 6>(rhs, rhs_offset);
        dot_column<2, BKStride, BColStride, 5>(rhs, rhs_offset);
        if constexpr (Accumulate) {
            for (uint32_t col = 0; col < 3; ++col) {
                if (carry_mask & (1u << (3 * row + col))) {
                    copy_tile(lhs, carry_index++, 0);
                    add_binary_tile_init();
                    add_binary_tile(0, 7 - col, 7 - col);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(7, output);
        pack_tile(6, output);
        pack_tile(5, output);
        tile_regs_release();
    }
}
}
