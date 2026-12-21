#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
template <int Offset, int Lower, int Upper, int Slots, int Column, int Vec, bool Merge>
sfpi_inline void project_vector(uint32_t band) {
    using namespace column_lanes;
    sfpi::vUInt value = 0u;
    if constexpr (Column < Upper && Column + 14 >= Lower) {
        value = range<Offset + Column, Slots>(band);
    }
    if constexpr (Merge || Column < Lower || Column + 14 >= Upper) {
        const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
        const sfpi::vInt col = lane + lane + Column;
        sfpi::vUInt result = 0u;
        if constexpr (Merge) {
            result = sfpi::dst_reg[64 + 2 * band + Vec].mode<bits>();
        }
        v_if(col >= Lower && col < Upper) { result = value; } v_endif;
        value = result;
    }
    sfpi::dst_reg[64 + 2 * band + Vec].mode<bits>() = value;
}

template <int Offset, int Lower, int Upper, int Slots, bool Merge = false>
void project() {
    for (uint32_t band = 0; band < 4; ++band) {
        project_vector<Offset, Lower, Upper, Slots, 0, 0, Merge>(band);
        project_vector<Offset, Lower, Upper, Slots, 1, 1, Merge>(band);
        project_vector<Offset, Lower, Upper, Slots, 16, 8, Merge>(band);
        project_vector<Offset, Lower, Upper, Slots, 17, 9, Merge>(band);
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0, constants = 1, normalized = 8, out = 16;
// The host packs two states, current and previous actions, context, and alive.
constexpr uint32_t state_width = 76, action_width = 29, context_width = 33;
constexpr uint32_t raw_context = 2 * (state_width + action_width);
constexpr uint32_t alive = raw_context + context_width;
constexpr uint32_t shared_tiles = alive / 32;
constexpr uint32_t context_start = alive % 32;
constexpr uint32_t context_tail = context_width - (32 - context_start);

template <int First, int Width>
void project_input() {
    constexpr uint32_t tile = First / 32;
    constexpr bool hi = First % 32 + Width > 32;
    copy_tile(in, tile, 0);
    if constexpr (hi) {
        copy_tile(in, tile + 1, 1);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::project<First % 32, 0, Width, hi ? 2 : 1>, 0, VectorMode::None)));
}

void pack_result(uint32_t slot) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(slot, out);
    tile_regs_release();
}

template <int First, int Width>
void emit_input() {
    tile_regs_acquire();
    project_input<First, Width>();
    pack_result(2);
}

template <int Tile>
void emit_normalized() {
    tile_regs_acquire();
    project_input<raw_context + 32 * Tile, Tile == 0 ? 32 : context_width % 32>();
    copy_tile(constants, Tile, 3);
    copy_tile(constants, 2 + Tile, 4);
    sub_binary_tile_init();
    sub_binary_tile(2, 3, 2);
    mul_binary_tile_init();
    mul_binary_tile(2, 4, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2, normalized);
    pack_tile(2, out);
    tile_regs_release();
}

void emit_replay() {
    for (uint32_t tile = 0; tile < shared_tiles; ++tile) {
        tile_regs_acquire();
        copy_tile(in, tile, 0);
        pack_result(0);
    }
    tile_regs_acquire();
    project_input<32 * shared_tiles, context_start>();
    copy_tile(normalized, 0, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<-static_cast<int>(context_start), context_start, 32, 1, true>, 0, VectorMode::None)));
    pack_result(2);

    tile_regs_acquire();
    copy_tile(normalized, 0, 0);
    copy_tile(normalized, 1, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<context_width - context_tail, 0, context_tail, 2>, 0, VectorMode::None)));
    copy_tile(in, shared_tiles, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::project<static_cast<int>(context_start) - static_cast<int>(context_tail), context_tail, context_tail + 1, 1, true>, 0, VectorMode::None)));
    pack_result(2);
}
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), norm_constants(constants), scratch(normalized), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    norm_constants.wait_front(4);
    for (uint32_t page = 0; page < count; ++page) {
        input.wait_front(8);
        output.reserve_back(18);
        scratch.reserve_back(2);
        emit_normalized<0>();
        emit_normalized<1>();
        scratch.push_back(2);
        scratch.wait_front(2);
        emit_input<0, 32>();
        emit_input<32, 32>();
        emit_input<64, state_width % 32>();
        emit_input<state_width, 32>();
        emit_input<state_width + 32, 32>();
        emit_input<state_width + 64, state_width % 32>();
        emit_input<2 * state_width, action_width>();
        emit_replay();
        output.push_back(18);
        scratch.pop_front(2);
        input.pop_front(8);
    }
    norm_constants.pop_front(4);
}
