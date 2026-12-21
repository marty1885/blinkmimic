#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/mac.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
template <int Offset, int Lower, int Upper, int Base, int Slots, int Dest, bool Merge, bool Negate, int Column, int Vec>
sfpi_inline void project_vector(uint32_t band) {
    using namespace column_lanes;
    constexpr int reg = Dest * 32 + Vec;
    sfpi::vUInt result = 0u;
    if constexpr (Merge) {
        result = sfpi::dst_reg[reg + 2 * band].mode<bits>();
    }
    if constexpr (Column < Upper && Column + 14 >= Lower) {
        auto x = range<Offset + Column, Slots, Base>(band);
        if constexpr (Negate) {
            x = x ^ 0x80000000u;
        }
        if constexpr (Column >= Lower && Column + 14 < Upper) {
            result = x;
        } else {
            const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
            const sfpi::vInt col = lane + lane + Column;
            v_if(col >= Lower && col < Upper) { result = x; } v_endif;
        }
    }
    sfpi::dst_reg[reg + 2 * band].mode<bits>() = result;
}

template <int Offset, int Lower, int Upper, int Base, int Slots, int Dest, bool Merge, bool Negate>
void project() {
    for (uint32_t band = 0; band < 4; ++band) {
        project_vector<Offset, Lower, Upper, Base, Slots, Dest, Merge, Negate, 0, 0>(band);
        project_vector<Offset, Lower, Upper, Base, Slots, Dest, Merge, Negate, 1, 1>(band);
        project_vector<Offset, Lower, Upper, Base, Slots, Dest, Merge, Negate, 16, 8>(band);
        project_vector<Offset, Lower, Upper, Base, Slots, Dest, Merge, Negate, 17, 9>(band);
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0, out = 16;

template <int Offset, int Lower, int Upper, int Base, int Slots, int Dest, bool Merge = false, bool Negate = false>
void project() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::project<Offset, Lower, Upper, Base, Slots, Dest, Merge, Negate>, 0, VectorMode::None)));
}

void forward(uint32_t cell) {
    switch (cell) {
        case 0:
            copy_tile(in, 0, 0);
            copy_tile(in, 2, 1);
            copy_tile(in, 3, 2);
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0);
            sub_binary_tile(0, 1, 0);
            copy_tile(in, 1, 1);
            project<-29, 29, 32, 1, 1, 0, true>();
            break;
        case 1:
            copy_tile(in, 0, 1);
            project<3, 0, 26, 1, 1, 0>();
            copy_tile(in, 1, 1);
            project<-26, 26, 29, 1, 1, 0, true>();
            copy_tile(in, 2, 1);
            project<-29, 29, 30, 1, 1, 0, true, true>();
            copy_tile(in, 3, 1);
            project<-30, 30, 31, 1, 1, 0, true, true>();
            copy_tile(in, 4, 1);
            project<-31, 31, 32, 1, 1, 0, true, true>();
            break;
        case 2:
            copy_tile(in, 0, 0);
            copy_tile(in, 1, 1);
            project<-29, 29, 32, 1, 1, 0, true>();
            break;
        default:
            copy_tile(in, 0, 1);
            project<3, 0, 3, 1, 1, 0>();
            break;
    }
    copy_tile(in, 6, 1);
    copy_tile(in, 7, 2);
    mac_tile_init<DataFormat::Float32>();
    mac_tile<DataFormat::Float32>(0, 1, 2, 0);
}

template <bool Mixed>
void backward(uint32_t cell, uint32_t mask) {
    const bool two = cell == 0 || cell == 3;
    constexpr uint32_t gradient = Mixed ? 2 : in;
    if constexpr (Mixed) {
        reconfig_data_format(gradient, gradient);
        copy_init(gradient);
    }
    copy_tile(gradient, 0, 0);
    if (two) {
        copy_tile(gradient, 1, 1);
    }
    if constexpr (Mixed) {
        reconfig_data_format(in, in);
        copy_init(in);
    }
    copy_tile(in, 2, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    if (two) {
        copy_tile(in, 3, 2);
        mul_binary_tile(1, 2, 1);
    }
    switch (cell) {
        case 0:
            project<0, 0, 29, 0, 1, 2>();
            project<29, 0, 29, 0, 2, 3>();
            break;
        case 1:
            project<26, 0, 3, 0, 1, 2>();
            project<29, 0, 1, 0, 1, 3, false, true>();
            project<30, 0, 1, 0, 1, 4, false, true>();
            project<31, 0, 1, 0, 1, 5, false, true>();
            break;
        case 2:
            project<0, 0, 29, 0, 1, 2>();
            break;
        default:
            project<29, 0, 6, 0, 2, 2>();
            break;
    }
    if (mask) {
        const uint32_t count = cell == 0 ? 2 : cell == 1 ? 4 : 1;
        for (uint32_t i = 0; i < count; ++i) {
            if (mask & (1u << i)) {
                copy_tile(in, 4 + i, 6);
                add_binary_tile_init();
                add_binary_tile(6, 2 + i, 2 + i);
            }
        }
    }
}
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr bool mixed = get_compile_time_arg_val(1);
    constexpr uint32_t output_cb = !reverse && mixed ? 18 : out;
    constexpr auto fp32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr auto bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t mask = get_arg_val<uint32_t>(2);
    CircularBuffer input(in), output(output_cb), gradient(2);
    compute_kernel_hw_startup(in, output_cb);
    copy_init(in);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t cell = work % 4;
        const uint32_t pages = reverse ? (cell == 0 ? 2 : cell == 1 ? 4 : 1) : 1;
        input.wait_front(8);
        if constexpr (reverse && mixed) {
            gradient.wait_front(2);
        }
        output.reserve_back(pages);
        tile_regs_acquire();
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        if constexpr (reverse) {
            constexpr uint32_t first_field[] = {0, 2, 6, 7};
            backward<mixed>(cell, (mask >> first_field[cell]) & ((1u << pages) - 1));
        } else {
            forward(cell);
            if constexpr (mixed) {
                typecast_tile_init<fp32, bf16>();
                typecast_tile<fp32, bf16>(0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < pages; ++i) {
            pack_tile((reverse ? 2 : 0) + i, output_cb);
        }
        tile_regs_release();
        output.push_back(pages);
        input.pop_front(8);
        if constexpr (reverse && mixed) {
            gradient.pop_front(2);
        }
    }
}
