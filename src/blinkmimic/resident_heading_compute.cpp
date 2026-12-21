#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <bool Backward>
inline void heading_pair() {
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 16; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const sfpi::vFloat a = sfpi::dst_reg[lane];
            const sfpi::vFloat b = sfpi::dst_reg[lane + 32];
            const sfpi::vFloat squared = a * a + b * b + 1.0e-9f;
            const sfpi::vUInt seed = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::sFloat16b(0x5f37)));
            sfpi::vFloat inv = sfpi::as<sfpi::vFloat>(seed - (sfpi::as<sfpi::vUInt>(squared) >> 1));
            const sfpi::vFloat half = squared * -0.5f;
#pragma GCC unroll 3
            for (uint32_t step = 0; step < 3; ++step) {
                inv = ((inv * inv) * half + 1.5f) * inv;
            }
            const sfpi::vFloat cosine = a * inv;
            const sfpi::vFloat sine = b * inv;
            if constexpr (Backward) {
                const sfpi::vFloat gc = sfpi::dst_reg[lane + 64];
                const sfpi::vFloat gs = sfpi::dst_reg[lane + 96];
                const sfpi::vFloat dot = cosine * gc + sine * gs;
                sfpi::dst_reg[lane] = (gc - cosine * dot) * inv;
                sfpi::dst_reg[lane + 32] = (gs - sine * dot) * inv;
            } else {
                sfpi::dst_reg[lane] = cosine;
                sfpi::dst_reg[lane + 32] = sine;
            }
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

void kernel_main() {
    constexpr bool backward = get_compile_time_arg_val(0);
    constexpr uint32_t inputs = backward ? 4 : 2;
    constexpr uint32_t in = 0;
    constexpr uint32_t out = 16;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in);
    CircularBuffer output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    for (uint32_t i = 0; i < count; ++i) {
        input.wait_front(inputs);
        output.reserve_back(2);
        tile_regs_acquire();
        for (uint32_t index = 0; index < inputs; ++index) {
            copy_tile(in, index, index);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::heading_pair<backward>, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        pack_tile(1, out);
        tile_regs_release();
        output.push_back(2);
        input.pop_front(inputs);
    }
}
