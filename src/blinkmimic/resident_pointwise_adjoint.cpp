#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
inline void sigmoid_adjoint() {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vFloat upstream = sfpi::dst_reg[0];
        const sfpi::vFloat activated = sfpi::dst_reg[32];
        const sfpi::vFloat slope = activated * (1.0f - activated);
        sfpi::dst_reg[0] = upstream * slope;
        sfpi::dst_reg += 1;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr bool accumulate = get_compile_time_arg_val(0);
    constexpr uint32_t num_inputs = accumulate ? 3 : 2;
    constexpr uint32_t input_id = 0;
    constexpr uint32_t output_id = 16;
    CircularBuffer input(input_id);
    CircularBuffer output(output_id);
    compute_kernel_hw_startup(input_id, output_id);
    copy_init(input_id);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    const uint32_t tiles = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < tiles; ++i) {
        input.wait_front(num_inputs);
        output.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < num_inputs; ++j) {
            copy_tile(input_id, j, j);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::sigmoid_adjoint, 0, VectorMode::RC_custom)));
        if constexpr (accumulate) {
            // Keep the gradient product rounded before adding the old gradient.
            add_binary_tile_init();
            add_binary_tile(2, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, output_id);
        tile_regs_release();
        output.push_back(1);
        input.pop_front(num_inputs);
    }
}
