#pragma once

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "resident_rotation_face_product.hpp"

#include "resident_rodrigues_rows.hpp"

template <uint32_t Row, uint32_t Schedule, bool KeepExpansion, uint32_t AngleCB>
inline void emit_row() {
    tile_regs_acquire();
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(AngleCB, j, j);
    }
    if constexpr (Schedule != 0 && Row < 3) {
        copy_tile(9, 0, 3);
        copy_tile(9, 1, 4);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rodrigues_row<Row, Schedule>, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    if constexpr (KeepExpansion || Row == 3) {
        pack_tile(0, 16);
        pack_tile(1, 16);
        pack_tile(2, 16);
    }
    if constexpr (Row == 3) {
        pack_tile(3, 16);
        if constexpr (Schedule != 0) {
            pack_tile(0, 9);
            pack_tile(1, 9);
        }
    } else if constexpr (Schedule != 0) {
        // The composition consumes the expansion on the same core.
        pack_tile(0, 8);
        pack_tile(1, 8);
        pack_tile(2, 8);
    }
    tile_regs_release();
}

template <uint32_t MatrixOffset>
inline void compose_rotation() {
    for (uint32_t row = 0; row < 3; ++row) {
        for (uint32_t col = 0; col < 3; ++col) {
            tile_regs_acquire();
            copy_tile(0, MatrixOffset + 3 * row, 0);
            copy_tile(8, col, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 2);
            for (uint32_t k = 1; k < 3; ++k) {
                copy_tile(0, MatrixOffset + 3 * row + k, 0);
                copy_tile(8, 3 * k + col, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                add_binary_tile_init();
                add_binary_tile(2, 0, 2);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, 16);
            tile_regs_release();
        }
    }
}

template <uint32_t Schedule, bool FaceMath, bool KeepExpansion, uint32_t AngleCB, uint32_t MatrixOffset>
inline void rodrigues_forward(CircularBuffer& expansion, CircularBuffer& coefficients) {
    constexpr bool compose = Schedule != 0;
    if constexpr (compose) {
        expansion.reserve_back(9);
        coefficients.reserve_back(2);
        emit_row<3, Schedule, KeepExpansion, AngleCB>();
        coefficients.push_back(2);
        coefficients.wait_front(2);
    }
    emit_row<0, Schedule, KeepExpansion, AngleCB>();
    emit_row<1, Schedule, KeepExpansion, AngleCB>();
    emit_row<2, Schedule, KeepExpansion, AngleCB>();
    if constexpr (compose) {
        coefficients.pop_front(2);
        expansion.push_back(9);
        expansion.wait_front(9);
        if constexpr (FaceMath) {
            resident_rotation::pack_face_product<3, 1, 3, 1>(0, MatrixOffset, 8, 0, 16);
        } else {
            compose_rotation<MatrixOffset>();
        }
        expansion.pop_front(9);
    } else {
        emit_row<3, 0, true, AngleCB>();
    }
}
