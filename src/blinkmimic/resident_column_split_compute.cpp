#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr int slots = get_compile_time_arg_val(0);
constexpr int outputs = get_compile_time_arg_val(1);
constexpr uint32_t carry_mask = get_compile_time_arg_val(2 + 2 * outputs);
constexpr int batch = 8 - slots - (carry_mask != 0);
constexpr int carry_slot = 7;
constexpr int carry_count = __builtin_popcount(carry_mask);
constexpr uint32_t in = 0, out = 16;
}

#ifdef TRISC_MATH
#include "sfpi.h"
#include "resident_column_lanes.hpp"

namespace ckernel::sfpu {
template <int Offset, int Width, int Slot, int Subcolumn, int Vec, bool Carry>
void project(uint32_t band) {
    using namespace column_lanes;
    sfpi::vUInt value = 0u;
    if constexpr (Subcolumn < Width) {
        value = range<Offset + Subcolumn, slots>(band);
        if constexpr (Subcolumn + 14 >= Width) {
            const sfpi::vInt lane = (sfpi::vConstTileId >> 1) & 7;
            v_if(lane >= (Width - Subcolumn + 1) / 2) { value = sfpi::vUInt(0u); } v_endif;
        }
    }
    if constexpr (Carry) {
        const sfpi::vFloat prior = sfpi::dst_reg[carry_slot * 32 + 2 * band + Vec];
        sfpi::dst_reg[Slot * 32 + 2 * band + Vec] = prior + sfpi::as<sfpi::vFloat>(value);
    } else {
        sfpi::dst_reg[Slot * 32 + 2 * band + Vec].mode<bits>() = value;
    }
}

template <int Index, int Slot>
void copy_split() {
    constexpr int offset = get_compile_time_arg_val(2 + 2 * Index);
    constexpr int width = get_compile_time_arg_val(3 + 2 * Index);
    constexpr bool carry = (carry_mask >> Index) & 1;
    for (uint32_t band = 0; band < 4; ++band) {
        project<offset, width, Slot, 0, 0, carry>(band);
        project<offset, width, Slot, 1, 1, carry>(band);
        project<offset, width, Slot, 16, 8, carry>(band);
        project<offset, width, Slot, 17, 9, carry>(band);
    }
}
}
#endif

namespace {
template <int Index, int Slot>
void emit_split() {
    if constexpr ((carry_mask >> Index) & 1) {
        constexpr int prior = slots + __builtin_popcount(carry_mask & ((1u << Index) - 1));
        copy_tile(in, prior, carry_slot);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::copy_split<Index, Slot>, 0, VectorMode::None)));
    if constexpr (Index + 1 < outputs && Slot + 1 < slots + batch) {
        emit_split<Index + 1, Slot + 1>();
    }
}

template <int Base>
void split_batch() {
    constexpr int count = outputs - Base < batch ? outputs - Base : batch;
    tile_regs_acquire();
    for (uint32_t i = 0; i < slots; ++i) {
        copy_tile(in, i, i);
    }
    emit_split<Base, slots>();
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(slots + i, out);
    }
    tile_regs_release();
    if constexpr (Base + batch < outputs) {
        split_batch<Base + batch>();
    }
}
}

void kernel_main() {
    const uint32_t work = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t item = 0; item < work; ++item) {
        input.wait_front(slots + carry_count);
        output.reserve_back(outputs);
        split_batch<0>();
        output.push_back(outputs);
        input.pop_front(slots + carry_count);
    }
}
