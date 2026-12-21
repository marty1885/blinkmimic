#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
namespace {
using namespace column_lanes;

template <int Column, int Slot>
void extract_scalar(uint32_t band) {
    auto value = range<Column, 1>(band);
    const sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
    v_if(col != 0) { value = sfpi::vUInt(0u); } v_endif;
    constexpr int out = Slot * 32;
    sfpi::dst_reg[out + 2 * band].mode<bits>() = value;
    sfpi::dst_reg[out + 2 * band + 1].mode<bits>() = sfpi::vUInt(0u);
    sfpi::dst_reg[out + 2 * band + 8].mode<bits>() = sfpi::vUInt(0u);
    sfpi::dst_reg[out + 2 * band + 9].mode<bits>() = sfpi::vUInt(0u);
}

template <int Start, int Offset>
void insert_scalar(uint32_t band) {
    constexpr int column = Start + Offset;
    constexpr int vector = (column / 16) * 8 + (column % 2);
    auto dst = sfpi::vUInt(sfpi::dst_reg[vector + 2 * band].mode<bits>());
    const auto src = rotate_right<(column % 16) / 2>(
        sfpi::vUInt(sfpi::dst_reg[(Offset + 1) * 32 + 2 * band].mode<bits>()));
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    v_if(lane == (column % 16) / 2) { dst = src; } v_endif;
    sfpi::dst_reg[vector + 2 * band].mode<bits>() = dst;
}

template <int Start, int Parity>
void extract_joint(uint32_t band) {
    const auto left = range<Start + Parity, 3>(band);
    auto right = range<Start + 16 + Parity, 3>(band);
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    v_if(lane >= (14 - Parity) / 2) { right = sfpi::vUInt(0u); } v_endif;
    sfpi::dst_reg[3 * 32 + 2 * band + Parity].mode<bits>() = left;
    sfpi::dst_reg[3 * 32 + 2 * band + 8 + Parity].mode<bits>() = right;
}

template <int Feature, int Target>
void assemble_joint_vector(uint32_t band) {
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    const sfpi::vInt col = lane + lane + Feature;
    sfpi::vUInt value = 0u;
    if constexpr (Feature < 41 && Feature + 14 >= 12) {
        value = range<Feature - 12, 1>(band);
        v_if(col < 12) { value = sfpi::vUInt(0u); } v_endif;
    }
    if constexpr (Feature + 14 >= 41 && Feature < 70) {
        const auto speed = range<Feature - 41 + 32, 2>(band);
        v_if(col >= 41) { value = speed; } v_endif;
        v_if(col >= 70) { value = sfpi::vUInt(0u); } v_endif;
    }
    sfpi::dst_reg[2 * 32 + Target + 2 * band].mode<bits>() = value;
}
}

template <uint32_t Tile>
void restore_delta() {
#pragma GCC unroll 4
    for (uint32_t vec = 0; vec < 16; ++vec) {
        const sfpi::vFloat delta = sfpi::dst_reg[Tile * 32 + vec];
        const sfpi::vFloat scale = sfpi::dst_reg[6 * 32 + vec];
        const sfpi::vFloat offset = sfpi::dst_reg[7 * 32 + vec];
        sfpi::dst_reg[Tile * 32 + vec] = delta * scale + offset;
    }
}

void copy_first_half() {
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 16; ++i) {
        const sfpi::vUInt value = sfpi::dst_reg[2 * 32 + i].mode<bits>();
        sfpi::dst_reg[i].mode<bits>() = value;
    }
}

template <int Start, bool Reverse>
void scalar_delta() {
    for (uint32_t band = 0; band < 4; ++band) {
        if constexpr (Reverse) {
            insert_scalar<Start, 0>(band);
            insert_scalar<Start, 1>(band);
            insert_scalar<Start, 2>(band);
            insert_scalar<Start, 3>(band);
            insert_scalar<Start, 4>(band);
            insert_scalar<Start, 5>(band);
        } else {
            extract_scalar<Start + 0, 1>(band);
            extract_scalar<Start + 1, 2>(band);
            extract_scalar<Start + 2, 3>(band);
            extract_scalar<Start + 3, 4>(band);
            extract_scalar<Start + 4, 5>(band);
            extract_scalar<Start + 5, 6>(band);
        }
    }
}

template <int Start>
void split_joint() {
    for (uint32_t band = 0; band < 4; ++band) {
        extract_joint<Start, 0>(band);
        extract_joint<Start, 1>(band);
    }
}

template <int Start>
void join_joint() {
    for (uint32_t band = 0; band < 4; ++band) {
        assemble_joint_vector<Start, 0>(band);
        assemble_joint_vector<Start + 1, 1>(band);
        assemble_joint_vector<Start + 16, 8>(band);
        assemble_joint_vector<Start + 17, 9>(band);
    }
}
template <int Face, int Parity>
void gather_joint_increments(uint32_t band) {
    constexpr int offset = 8 * Face + Parity;
    constexpr int feature = 16 * Face + Parity;
    const uint32_t vec = offset + 2 * band;
    sfpi::dst_reg[5 * 32 + vec].mode<bits>() = range<12 + feature, 3>(band);
    auto rate_delta = sfpi::as<sfpi::vFloat>(range<41 + feature, 3>(band));
    const sfpi::vFloat rate = sfpi::dst_reg[4 * 32 + vec];
    sfpi::dst_reg[6 * 32 + vec] = rate + rate_delta;
}

void gather_integrated_joints() {
    for (uint32_t band = 0; band < 4; ++band) {
        gather_joint_increments<0, 0>(band);
        gather_joint_increments<0, 1>(band);
        gather_joint_increments<1, 0>(band);
        gather_joint_increments<1, 1>(band);
    }
}

void integrate_joint_positions(uint32_t a_bits, uint32_t b_bits) {
    for (uint32_t vec = 0; vec < 16; ++vec) {
        sfpi::vFloat drift;
        {
            const sfpi::vFloat rate = sfpi::dst_reg[4 * 32 + vec];
            const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(a_bits));
            drift = rate * a;
        }
        {
            const sfpi::vFloat new_rate = sfpi::dst_reg[6 * 32 + vec];
            const sfpi::vFloat b = sfpi::as<sfpi::vFloat>(sfpi::vUInt(b_bits));
            drift = drift + new_rate * b;
        }
        const sfpi::vFloat increment = sfpi::dst_reg[5 * 32 + vec];
        const sfpi::vFloat previous = sfpi::dst_reg[3 * 32 + vec];
        sfpi::dst_reg[5 * 32 + vec] = previous + (increment + drift);
    }
}

void integrate_joints_backward(uint32_t weight_bits) {
    const sfpi::vFloat weight = sfpi::as<sfpi::vFloat>(sfpi::vUInt(weight_bits));
    for (uint32_t vec = 0; vec < 16; ++vec) {
        const sfpi::vFloat dq = sfpi::dst_reg[vec];
        const sfpi::vFloat dr = sfpi::dst_reg[32 + vec];
        sfpi::dst_reg[32 + vec] = dr + dq * weight;
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0;
constexpr uint32_t out = 16;

constexpr uint32_t factors = 1;

template <uint32_t Tile, bool Reverse>
void transform_delta(uint32_t column) {
    unary_bcast_init<BroadcastType::ROW>(factors);
    unary_bcast<BroadcastType::ROW>(factors, column, 6);
    if constexpr (!Reverse) {
        unary_bcast<BroadcastType::ROW>(factors, column + 3, 7);
    }
    unary_bcast_uninit<BroadcastType::ROW>(factors);
    if constexpr (Reverse) {
        mul_binary_tile_init();
        mul_binary_tile(Tile, 6, Tile);
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::restore_delta<Tile>, 0, VectorMode::None)));
    }
    copy_init(in);
}

constexpr uint32_t restored = 8, narrow_input = 2, narrow_output = 17;

template <bool Mixed>
void restore_tiles() {
    constexpr uint32_t source = Mixed ? narrow_input : in;
    cb_reserve_back(restored, 3);
    tile_regs_acquire();
    if constexpr (Mixed) {
        reconfig_data_format(source, source);
    }
    copy_init(source);
    for (uint32_t page = 0; page < 3; ++page) {
        copy_tile(source, page, page);
    }
    if constexpr (Mixed) {
        reconfig_data_format(in, in);
    }
    transform_delta<0, false>(0);
    transform_delta<1, false>(1);
    transform_delta<2, false>(2);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t page = 0; page < 3; ++page) {
        pack_tile(page, restored);
    }
    tile_regs_release();
    cb_push_back(restored, 3);
}

template <int Start, bool Affine>
void unpack_scalars() {
    constexpr uint32_t source = Affine ? restored : in;
    tile_regs_acquire();
    copy_init(source);
    copy_tile(source, 0, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::scalar_delta<Start, false>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 1; j <= 6; ++j) {
        pack_tile(j, out);
    }
    tile_regs_release();
}

template <int Start, bool Affine>
void unpack_joint() {
    constexpr uint32_t source = Affine ? restored : in;
    tile_regs_acquire();
    copy_init(source);
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(source, j, j);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::split_joint<Start>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(3, out);
    tile_regs_release();
}

template <bool Affine, bool Mixed>
void forward_joints(uint32_t a, uint32_t b) {
    constexpr uint32_t source = Affine ? restored : in;
    tile_regs_acquire();
    copy_init(source);
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(source, j, j);
    }
    copy_init(in);
    copy_tile(in, Mixed ? 0 : 3, 3);
    copy_tile(in, Mixed ? 1 : 4, 4);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::gather_integrated_joints, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::integrate_joint_positions, 0, VectorMode::None, a, b)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(5, out);
    pack_tile(6, out);
    tile_regs_release();
}

void backward_joints(uint32_t sum) {
    tile_regs_acquire();
    copy_tile(in, 12, 0);
    copy_tile(in, 13, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::integrate_joints_backward, 0, VectorMode::None, sum)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, out);
    tile_regs_release();
}

template <int Start, bool Integrate, bool Affine, bool Mixed>
void pack_delta(uint32_t b) {
    tile_regs_acquire();
    copy_tile(in, 12, 0);
    copy_tile(in, 13, 1);
    if constexpr (Integrate && Start != 0) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::integrate_joints_backward, 0, VectorMode::None, b)));
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::join_joint<Start>, 0, VectorMode::None)));
    if constexpr (Start == 0) {
        // Move the two leading faces of the joint result before reusing its slot.
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::copy_first_half, 0, VectorMode::None)));
        for (uint32_t j = 0; j < 6; ++j) {
            copy_tile(in, j, j + 1);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::scalar_delta<0, true>, 0, VectorMode::None)));
        for (uint32_t j = 0; j < 6; ++j) {
            copy_tile(in, j + 6, j + 1);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::scalar_delta<6, true>, 0, VectorMode::None)));
    }
    constexpr uint32_t output_tile = Start == 0 ? 0 : 2;
    if constexpr (Affine) {
        transform_delta<output_tile, true>(Start / 32);
    }
    if constexpr (Mixed) {
        constexpr auto fp32 = static_cast<uint32_t>(DataFormat::Float32);
        constexpr auto bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
        typecast_tile_init<fp32, bf16>();
        typecast_tile<fp32, bf16>(output_tile);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(output_tile, Mixed ? narrow_output : out);
    tile_regs_release();
}
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr bool reverse = (mode & 1) != 0;
    constexpr bool integrate = (mode & 2) != 0;
    constexpr bool affine = (mode & 4) != 0;
    constexpr bool mixed = (mode & 8) != 0;
    constexpr uint32_t input_size = reverse ? 14 : (integrate ? 5 : 3) - (mixed ? 3 : 0);
    constexpr uint32_t output_size = reverse ? (integrate ? 4 : 3) - (mixed ? 3 : 0) : 14;
    const uint32_t count = get_arg_val<uint32_t>(0);
    uint32_t a = 0, b = 0, sum = 0;
    if constexpr (integrate) {
        a = get_arg_val<uint32_t>(2);
        b = get_arg_val<uint32_t>(3);
        sum = get_arg_val<uint32_t>(4);
    }
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    if constexpr (affine) {
        cb_wait_front(factors, reverse ? 3 : 6);
    }
    for (uint32_t work = 0; work < count; ++work) {
        if constexpr (input_size != 0) {
            input.wait_front(input_size);
        }
        if constexpr (output_size != 0) {
            output.reserve_back(output_size);
        }
        if constexpr (mixed && !reverse) {
            cb_wait_front(narrow_input, 3);
        }
        if constexpr (reverse) {
            if constexpr (mixed) {
                cb_reserve_back(narrow_output, 3);
                pack_reconfig_data_format(narrow_output);
            }
            pack_delta<0, integrate, affine, mixed>(b);
            pack_delta<32, integrate, affine, mixed>(b);
            pack_delta<64, integrate, affine, mixed>(b);
            if constexpr (mixed) {
                cb_push_back(narrow_output, 3);
                pack_reconfig_data_format(out);
            }
            if constexpr (integrate) {
                backward_joints(sum);
            }
        } else {
            if constexpr (affine) {
                restore_tiles<mixed>();
                cb_wait_front(restored, 3);
            }
            unpack_scalars<0, affine>();
            unpack_scalars<6, affine>();
            if constexpr (integrate) {
                forward_joints<affine, mixed>(a, b);
            } else {
                unpack_joint<12, affine>();
                unpack_joint<41, affine>();
            }
            if constexpr (affine) {
                cb_pop_front(restored, 3);
            }
            if constexpr (mixed) {
                cb_pop_front(narrow_input, 3);
            }
        }
        if constexpr (output_size != 0) {
            output.push_back(output_size);
        }
        if constexpr (input_size != 0) {
            input.pop_front(input_size);
        }
    }
}
