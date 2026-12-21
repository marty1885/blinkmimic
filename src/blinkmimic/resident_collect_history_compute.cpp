#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
sfpi_inline sfpi::vFloat fresh_rows(uint32_t band) {
    using namespace column_lanes;
    // Fresh is column 99, which occupies odd lane 1 in its tile.
    sfpi::vUInt flag = sfpi::dst_reg[6 * 32 + 1 + 2 * band].mode<bits>();
    const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
    v_if(lane != 1) { flag = sfpi::vUInt(0); } v_endif;
#pragma GCC unroll 7
    for (uint32_t shift = 0; shift < 7; ++shift) {
        flag = flag | sfpi::vUInt(sfpi::subvec_shflror1(flag));
    }
    return sfpi::as<sfpi::vFloat>(flag);
}

template <int Page, int Column, int Vec>
sfpi_inline void select_columns(uint32_t band, sfpi::vFloat fresh) {
    using namespace column_lanes;
    constexpr int obs_start = (Page * 32) % 99;
    constexpr int remaining = 99 - obs_start;
    constexpr int obs_offset = obs_start % 32;
    constexpr int obs_slots = obs_start / 32 < 3 ? 2 : 1;
    constexpr int newest = 9 * 99 - Page * 32;
    constexpr int width = 990 - Page * 32;
    sfpi::vUInt result = 0u;
    if constexpr (Column < width) {
        auto obs = range<obs_offset + Column, obs_slots, 2>(band);
        const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
        const sfpi::vInt col = lane + lane + Column;
        if constexpr (remaining < 32 && Column + 14 >= remaining) {
            const auto next = range<Column - remaining, 2, 4>(band);
            v_if(col >= remaining) { obs = next; } v_endif;
        }
        result = obs;
        if constexpr (newest > Column && Page <= 27) {
            const auto old = range<3 + Column, Page == 27 ? 1 : 2>(band);
            v_if(fresh <= 0.0f && col < newest) { result = old; } v_endif;
        }
        if constexpr (Column + 14 >= width) {
            v_if(col >= width) { result = sfpi::vUInt(0); } v_endif;
        }
    }
    sfpi::dst_reg[7 * 32 + Vec + 2 * band].mode<bits>() = result;
}

template <int Page>
void shift_history() {
    for (uint32_t band = 0; band < 4; ++band) {
        const auto fresh = fresh_rows(band);
        select_columns<Page, 0, 0>(band, fresh);
        select_columns<Page, 1, 1>(band, fresh);
        select_columns<Page, 16, 8>(band, fresh);
        select_columns<Page, 17, 9>(band, fresh);
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0, out = 16;

// Keep the tile-loading code shared across the compile-time SFPU projections.
// Hardware profiling reserves part of the per-program code buffer.
__attribute__((noinline, noclone)) void load_history_inputs(uint32_t page) {
    const uint32_t obs_offset = page * 32 % 99;
    const uint32_t obs_page = obs_offset / 32;
    const uint32_t remaining = 99 - obs_offset;
    if (page <= 27) {
        copy_tile(in, page + 3, 0);
        if (page < 27) {
            copy_tile(in, page + 4, 1);
        }
    }
    copy_tile(in, 31 + obs_page, 2);
    if (obs_page < 3) {
        copy_tile(in, 32 + obs_page, 3);
    }
    if (remaining < 32) {
        copy_tile(in, 31, 4);
        copy_tile(in, 32, 5);
    }
    copy_tile(in, 34, 6);
}

template <int Page>
void emit_history() {
    tile_regs_acquire();
    load_history_inputs(Page);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::shift_history<Page>, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(7, out);
    tile_regs_release();
    if constexpr (Page + 1 < 31) {
        emit_history<Page + 1>();
    }
}
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t item = 0; item < count; ++item) {
        input.wait_front(35);
        output.reserve_back(31);
        emit_history<0>();
        output.push_back(31);
        input.pop_front(35);
    }
}
