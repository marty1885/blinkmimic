#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
constexpr auto bits = get_compile_time_arg_val(1) ? sfpi::DataLayout::U32 : sfpi::DataLayout::U16;

template <int Channel, int Face, int Parity>
void route(uint32_t band, bool reverse) {
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    const sfpi::vInt column = lane + lane + (16 * Face + Parity);
    constexpr uint32_t vector = Face * 8 + Parity;
    if (reverse) {
        sfpi::vUInt result = 0u;
        if constexpr (Face == 0) {
            constexpr int source = 3 * Channel + Parity;
            constexpr int shift = (source % 16) / 2;
            constexpr int src_vec = (source / 16) * 8 + source % 2;
            auto data = sfpi::vUInt(sfpi::dst_reg[src_vec + 2 * band].mode<bits>());
            constexpr bool crosses_face = source % 16 + 2 >= 16 && source / 16 == 0 && Parity == 0;
            sfpi::vUInt next = 0u;
            if constexpr (crosses_face) {
                next = sfpi::dst_reg[src_vec + 8 + 2 * band].mode<bits>();
            }
#pragma GCC unroll 8
            for (int i = shift; i < 8 && shift != 0; ++i) {
                data = sfpi::subvec_shflror1(data);
                if constexpr (crosses_face) {
                    next = sfpi::subvec_shflror1(next);
                }
            }
            if constexpr (crosses_face) {
                v_if(lane >= 8 - shift) { data = next; } v_endif;
            }
            v_if(column < 3) { result = data; } v_endif;
        }
        sfpi::dst_reg[32 + vector + 2 * band].mode<bits>() = result;
    } else if constexpr (3 * Channel <= 16 * Face + Parity + 14 &&
                         3 * Channel + 2 >= 16 * Face + Parity) {
        constexpr int relative = 16 * Face + Parity - 3 * Channel;
        constexpr int src_parity = (relative + 32) % 2;
        constexpr int shift = (((relative + 32) / 2) % 8);
        auto data = sfpi::vUInt(sfpi::dst_reg[src_parity + 2 * band].mode<bits>());
#pragma GCC unroll 8
        for (int i = shift; i < 8 && shift != 0; ++i) {
            data = sfpi::subvec_shflror1(data);
        }
        auto dest = sfpi::vUInt(sfpi::dst_reg[32 + vector + 2 * band].mode<bits>());
        v_if(column >= 3 * Channel && column <= 3 * Channel + 2) { dest = data; } v_endif;
        sfpi::dst_reg[32 + vector + 2 * band].mode<bits>() = dest;
    }
}

template <int Channel, bool Reverse>
void tail() {
    for (uint32_t band = 0; band < 4; ++band) {
        route<Channel, 0, 0>(band, Reverse);
        route<Channel, 0, 1>(band, Reverse);
        route<Channel, 1, 0>(band, Reverse);
        route<Channel, 1, 1>(band, Reverse);
    }
}

void clear() {
    for (uint32_t i = 0; i < 16; ++i) {
        sfpi::dst_reg[32 + i].mode<bits>() = sfpi::vUInt(0u);
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0, out = 16, history = 10;
constexpr bool reverse = get_compile_time_arg_val(0);

template <int Channel>
void route_tails() {
    if constexpr (reverse) {
        tile_regs_acquire();
        copy_tile(in, 0, 0);
    } else {
        copy_tile(in, Channel, 0);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::tail<Channel, reverse>, 0, VectorMode::None)));
    if constexpr (reverse) {
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, out);
        tile_regs_release();
    }
    if constexpr (Channel + 1 < history) {
        route_tails<Channel + 1>();
    }
}
}

void kernel_main() {
    constexpr uint32_t in_size = reverse ? 1 : history;
    constexpr uint32_t out_size = reverse ? history : 1;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t work = 0; work < count; ++work) {
        input.wait_front(in_size);
        output.reserve_back(out_size);
        if constexpr (!reverse) {
            tile_regs_acquire();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::clear, 0, VectorMode::None)));
        }
        route_tails<0>();
        if constexpr (!reverse) {
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1, out);
            tile_regs_release();
        }
        output.push_back(out_size);
        input.pop_front(in_size);
    }
}
