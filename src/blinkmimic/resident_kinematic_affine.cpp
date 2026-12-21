#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <uint32_t Mode>
inline void state_affine(uint32_t a_bits, uint32_t b_bits, uint32_t sum_bits) {
    const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(a_bits));
    const sfpi::vFloat b = sfpi::as<sfpi::vFloat>(sfpi::vUInt(b_bits));
    const sfpi::vFloat sum = sfpi::as<sfpi::vFloat>(sfpi::vUInt(sum_bits));
    for (uint32_t i = 0; i < 8; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const sfpi::vFloat x = sfpi::dst_reg[lane];
            const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
            if constexpr (Mode == 0) {
                const sfpi::vFloat next = x + y;
                sfpi::dst_reg[lane] = next;
                sfpi::dst_reg[lane + 32] = x * a + next * b;
            } else if constexpr (Mode == 1) {
                const sfpi::vFloat old = sfpi::dst_reg[lane + 64];
                const sfpi::vFloat delta = sfpi::dst_reg[lane + 96];
                const sfpi::vFloat new_speed = old + delta;
                sfpi::dst_reg[lane] = x + (y + (old * a + new_speed * b));
                sfpi::dst_reg[lane + 32] = new_speed;
            } else {
                sfpi::dst_reg[lane] = x + y * sum;
                sfpi::dst_reg[lane + 32] = x + y * b;
            }
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

namespace {
constexpr uint32_t in = 0;
constexpr uint32_t out = 16;

template <uint32_t Mode>
void emit_affine(uint32_t x, uint32_t y, uint32_t a, uint32_t b, uint32_t sum) {
    tile_regs_acquire();
    copy_tile(in, x, 0);
    copy_tile(in, y, 1);
    if constexpr (Mode == 1) {
        copy_tile(in, y + 1, 2);
        copy_tile(in, y + 2, 3);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::state_affine<Mode>, 0, VectorMode::RC_custom, a, b, sum)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    pack_tile(1, out);
    tile_regs_release();
}
}

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    constexpr bool backward = mode == 1 || mode == 3;
    constexpr bool joint_only = mode >= 2;
    constexpr uint32_t input_count = joint_only ? (backward ? 2 : 4) : (backward ? 6 : 8);
    constexpr uint32_t output_count = joint_only ? 2 : 6;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t a = get_arg_val<uint32_t>(2);
    const uint32_t b = get_arg_val<uint32_t>(3);
    const uint32_t sum = get_arg_val<uint32_t>(4);
    CircularBuffer input(in);
    CircularBuffer output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    for (uint32_t tile = 0; tile < count; ++tile) {
        input.wait_front(input_count);
        output.reserve_back(output_count);
        if constexpr (joint_only) {
            if constexpr (backward) {
                emit_affine<2>(1, 0, a, b, sum);
            } else {
                emit_affine<1>(0, 1, a, b, sum);
            }
        } else if constexpr (backward) {
            emit_affine<2>(0, 1, a, b, sum);
            emit_affine<2>(2, 3, a, b, sum);
            emit_affine<2>(5, 4, a, b, sum);
        } else {
            emit_affine<0>(0, 1, a, b, sum);
            emit_affine<0>(2, 3, a, b, sum);
            emit_affine<1>(4, 5, a, b, sum);
        }
        output.push_back(output_count);
        input.pop_front(input_count);
    }
}
