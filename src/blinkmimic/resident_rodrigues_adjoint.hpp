#pragma once

#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "resident_rotation_face_product.hpp"
#include "resident_rodrigues_rows.hpp"

namespace resident_rodrigues_adjoint {
constexpr uint32_t in = 0;
#ifdef FUSED_GEOMETRY_REVERSE
constexpr uint32_t work = 12;
constexpr uint32_t radial = 13;
constexpr uint32_t rotation_grad = 14;
constexpr uint32_t expansion_cb = 15;
#else
constexpr uint32_t work = 8;
constexpr uint32_t radial = 9;
constexpr uint32_t rotation_grad = 10;
constexpr uint32_t expansion_cb = 11;
#endif
constexpr uint32_t out = 16;

ALWI void add(uint32_t a, uint32_t b, uint32_t c) {
    add_binary_tile_init();
    add_binary_tile(a, b, c);
}

ALWI void sub(uint32_t a, uint32_t b, uint32_t c) {
    sub_binary_tile_init();
    sub_binary_tile(a, b, c);
}

ALWI void mul(uint32_t a, uint32_t b, uint32_t c) {
    mul_binary_tile_init();
    mul_binary_tile(a, b, c);
}

ALWI void emit(uint32_t dst, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(dst, cb);
    tile_regs_release();
}

// Keep the right-hand product gradient on this core for the Rodrigues adjoint.
template <bool Left, uint32_t Target>
ALWI void compose_adjoint() {
    for (uint32_t row = 0; row < 3; ++row) {
        for (uint32_t col = 0; col < 3; ++col) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 3; ++k) {
                if constexpr (Left) {
                    copy_tile(in, 12 + 3 * row + k, 0);
                    copy_tile(in, 25 + 3 * col + k, 1);
                } else {
                    copy_tile(in, 3 + 3 * k + row, 0);
                    copy_tile(in, 12 + 3 * k + col, 1);
                }
                if (k == 0) {
                    mul(0, 1, 2);
                } else {
                    mul(0, 1, 0);
                    add(2, 0, 2);
                }
            }
            emit(2, Target);
        }
    }
}

template <uint32_t Row>
void rebuild_expansion() {
    tile_regs_acquire();
    for (uint32_t i = 0; i < 3; ++i) {
        copy_tile(in, i, i);
    }
    copy_tile(in, 21, 3);
    copy_tile(in, 22, 4);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rodrigues_row<Row, 2>, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 3; ++i) {
        pack_tile(i, expansion_cb);
    }
    tile_regs_release();
}

template <bool Placed>
ALWI void load_rotation_grad(uint32_t index, uint32_t dst) {
    if constexpr (Placed) {
        copy_tile(rotation_grad, index - 3, dst);
    } else {
        copy_tile(in, index, dst);
    }
}

template <uint32_t Schedule, bool FaceMath, uint32_t MatrixCB = out, uint32_t AngleCB = out>
void run(uint32_t carry_mask, CircularBuffer& temporary, CircularBuffer& radial_term,
         CircularBuffer& gradient, CircularBuffer& expansion) {
    constexpr bool placed = Schedule != 0;
    constexpr bool face_math = FaceMath;
    constexpr bool joint = Schedule >= 2;
    constexpr bool rebuild = Schedule == 3;
    constexpr bool carry = Schedule == 4;
    constexpr uint32_t coefficient = placed ? 21 : 12;
    constexpr uint32_t skew_positive[] = {10, 5, 6};
    constexpr uint32_t skew_negative[] = {8, 9, 4};
    if constexpr (joint) {
        if constexpr (rebuild) {
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            expansion.reserve_back(9);
            rebuild_expansion<0>();
            rebuild_expansion<1>();
            rebuild_expansion<2>();
            expansion.push_back(9);
            expansion.wait_front(9);
            resident_rotation::pack_face_product<3, 1, 1, 3>(in, 12, expansion_cb, 0, MatrixCB);
            expansion.pop_front(9);
        } else if constexpr (carry) {
            resident_rotation::pack_face_product<3, 1, 1, 3, true>(in, 12, in, 25, MatrixCB, 34, carry_mask);
        } else if constexpr (face_math) {
            resident_rotation::pack_face_product<3, 1, 1, 3>(in, 12, in, 25, MatrixCB);
        } else {
            compose_adjoint<true, MatrixCB>();
        }
    }
    if constexpr (placed) {
        gradient.reserve_back(9);
        if constexpr (face_math) {
            resident_rotation::pack_face_product<1, 3, 3, 1>(in, 3, in, 12, rotation_grad);
        } else {
            compose_adjoint<false, rotation_grad>();
        }
        gradient.push_back(9);
        gradient.wait_front(9);
    }
    temporary.reserve_back(6);
    // Three components of the antisymmetric covector.
    for (uint32_t i = 0; i < 3; ++i) {
        tile_regs_acquire();
        load_rotation_grad<placed>(skew_positive[i], 0);
        load_rotation_grad<placed>(skew_negative[i], 1);
        sub(0, 1, 0);
        emit(0, work);
    }
    // u = (G + G^T - 2 tr(G) I)v. The two other diagonal
    // terms directly supply the diagonal of the trace-adjusted matrix.
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t j = (i + 1) % 3;
        uint32_t k = (i + 2) % 3;
        tile_regs_acquire();
        load_rotation_grad<placed>(3 + 3 * i + j, 0);
        load_rotation_grad<placed>(3 + 3 * j + i, 1);
        add(0, 1, 0);
        copy_tile(in, j, 1);
        mul(0, 1, 2);

        load_rotation_grad<placed>(3 + 3 * i + k, 0);
        load_rotation_grad<placed>(3 + 3 * k + i, 1);
        add(0, 1, 0);
        copy_tile(in, k, 1);
        mul(0, 1, 0);
        add(2, 0, 2);

        load_rotation_grad<placed>(3 + 4 * j, 0);
        load_rotation_grad<placed>(3 + 4 * k, 1);
        add(0, 1, 0);
        copy_tile(in, i, 1);
        mul(0, 1, 0);
        add(0, 0, 0);
        sub(2, 0, 2);
        emit(2, work);
    }
    temporary.push_back(6);
    temporary.wait_front(6);

    radial_term.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 3; ++i) {
        copy_tile(in, i, 0);
        copy_tile(work, i, 1);
        if (i == 0) {
            mul(0, 1, 2);
        } else {
            mul(0, 1, 1);
            add(2, 1, 2);
        }
        copy_tile(work, i + 3, 1);
        if (i == 0) {
            mul(0, 1, 3);
        } else {
            mul(0, 1, 1);
            add(3, 1, 3);
        }
    }
    copy_tile(in, coefficient + 2, 0);
    mul(2, 0, 2);
    add(2, 2, 2);
    copy_tile(in, coefficient + 3, 0);
    mul(3, 0, 3);
    add(2, 3, 2);
    emit(2, radial);
    radial_term.push_back(1);
    radial_term.wait_front(1);

    for (uint32_t i = 0; i < 3; ++i) {
        tile_regs_acquire();
        copy_tile(work, i, 0);
        copy_tile(in, coefficient + 0, 1);
        mul(0, 1, 2);
        copy_tile(work, i + 3, 0);
        copy_tile(in, coefficient + 1, 1);
        mul(0, 1, 0);
        add(2, 0, 2);
        copy_tile(in, i, 0);
        copy_tile(radial, 0, 1);
        mul(0, 1, 0);
        add(2, 0, 2);
        if constexpr (AngleCB == out) {
            emit(2, out);
        } else {
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, AngleCB);
            pack_tile(2, out);
            tile_regs_release();
        }
    }
    radial_term.pop_front(1);
    temporary.pop_front(6);
    if constexpr (placed) {
        gradient.pop_front(9);
    }
}
}
