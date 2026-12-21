#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
template <int Tile>
sfpi_inline sfpi::vFloat spread(uint32_t band) {
    using namespace column_lanes;
    sfpi::vUInt scalar = sfpi::dst_reg[Tile * 32 + 2 * band].mode<bits>();
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    v_if(lane != 0) { scalar = sfpi::vUInt(0); } v_endif;
    scalar = scalar | rotate_right<1>(scalar);
    scalar = scalar | rotate_right<2>(scalar);
    scalar = scalar | rotate_right<4>(scalar);
    return sfpi::as<sfpi::vFloat>(scalar);
}

template <int Parity, bool First>
sfpi_inline void dot_lane(uint32_t band) {
    constexpr uint32_t temp = 7 * 32 + 8 + Parity;
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    sfpi::vFloat matrix = spread<0>(band);
    const auto a1 = spread<1>(band);
    if constexpr (Parity == 0) {
        v_if(lane == 2 || lane == 4) { matrix = a1; } v_endif;
    } else {
        v_if(lane == 0 || lane == 4) { matrix = a1; } v_endif;
    }
    const auto a2 = spread<2>(band);
    v_if(lane == (Parity == 0 ? 1 : 2) || lane == 5) { matrix = a2; } v_endif;
    sfpi::dst_reg[temp + 2 * band] = matrix;

    sfpi::vFloat input = spread<3>(band);
    const auto velocity = spread<4>(band);
    v_if(lane >= (Parity == 0 ? 2 : 1)) { input = velocity; } v_endif;
    const auto reference = spread<5 + Parity>(band);
    v_if(lane >= 3) { input = reference; } v_endif;
    const sfpi::vFloat lhs = sfpi::dst_reg[temp + 2 * band];
    const sfpi::vFloat product = lhs * input;
    sfpi::vFloat result = product;
    if constexpr (!First) {
        // Preserve the standalone product's FP32 rounding before the add.
        sfpi::dst_reg[temp + 2 * band] = product;
        const sfpi::vFloat rounded = sfpi::dst_reg[temp + 2 * band];
        const sfpi::vFloat accumulated = sfpi::dst_reg[7 * 32 + 2 * band + Parity];
        result = accumulated + rounded;
    }
    v_if(lane >= 6) { result = sfpi::vFloat(0.0f); } v_endif;
    sfpi::dst_reg[7 * 32 + 2 * band + Parity] = result;
}

template <bool First>
void dot_term() {
    for (uint32_t band = 0; band < 4; ++band) {
        dot_lane<0, First>(band);
        dot_lane<1, First>(band);
    }
}

template <int First, int Width, int Src, int Dst>
void project() {
    using namespace column_lanes;
    for (uint32_t band = 0; band < 4; ++band) {
        auto left = range<First, 1, Src>(band);
        auto right = range<First + 1, 1, Src>(band);
        const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
        v_if(lane + lane >= Width) { left = sfpi::vUInt(0); } v_endif;
        v_if(lane + lane + 1 >= Width) { right = sfpi::vUInt(0); } v_endif;
        sfpi::dst_reg[Dst * 32 + 2 * band].mode<bits>() = left;
        sfpi::dst_reg[Dst * 32 + 2 * band + 1].mode<bits>() = right;
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0, out = 16;

template <int Inner>
void term() {
    for (uint32_t i = 0; i < 3; ++i) {
        copy_tile(in, 3 * i + Inner, i);
    }
    for (uint32_t j = 0; j < 4; ++j) {
        copy_tile(in, 9 + Inner * 4 + j, 3 + j);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::dot_term<Inner == 0>, 0, VectorMode::None)));
}

void forward() {
    tile_regs_acquire();
    term<0>();
    term<1>();
    term<2>();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<0, 3, 7, 0>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<3, 3, 7, 1>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<6, 6, 7, 2>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    pack_tile(1, out);
    pack_tile(2, out);
    tile_regs_release();
}

template <int Row>
void split_covectors() {
    tile_regs_acquire();
    for (uint32_t i = 0; i < 3; ++i) {
        copy_tile(in, i, i);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<Row, 1, 0, 3>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<Row, 1, 1, 4>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<2 * Row, 1, 2, 5>, 0, VectorMode::None)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<2 * Row + 1, 1, 2, 6>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 3; i < 7; ++i) {
        pack_tile(i, out);
    }
    tile_regs_release();
}
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t inputs = reverse ? 3 : 21;
    constexpr uint32_t outputs = reverse ? 12 : 3;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer read(in), write(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t i = 0; i < count; ++i) {
        read.wait_front(inputs);
        write.reserve_back(outputs);
        if constexpr (reverse) {
            split_covectors<0>();
            split_covectors<1>();
            split_covectors<2>();
        } else {
            forward();
        }
        write.push_back(outputs);
        read.pop_front(inputs);
    }
}
