#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void select_elu_slope() {
#pragma GCC unroll 4
    for (uint32_t reg = 0; reg < 32; ++reg) {
        const sfpi::vFloat y = sfpi::dst_reg[32 + reg];
        v_if(y > 0.0f) {
            sfpi::dst_reg[reg] = sfpi::vFloat(1.0f);
        }
        v_endif;
    }
}
}
#endif

void kernel_main() {
    constexpr uint32_t input_cb = 0, ones_cb = 8, slope_cb = 9, output_cb = 16;
#ifdef MIXED_ELU_RESULTS
    constexpr uint32_t elu_cb = 1, elu_index = 0, input_pages = 1;
#else
    constexpr uint32_t elu_cb = input_cb, elu_index = 1, input_pages = 2;
#endif
    CircularBuffer activation(elu_cb);
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(input_cb), ones(ones_cb), slope(slope_cb), output(output_cb);
    compute_kernel_hw_startup(input_cb, ones_cb, output_cb);
    ones.reserve_back(1);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, 1.0f);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, ones_cb);
    tile_regs_release();
    ones.push_back(1);
    ones.wait_front(1);

    for (uint32_t page = 0; page < count; ++page) {
        input.wait_front(input_pages);
#ifdef MIXED_ELU_RESULTS
        activation.wait_front(1);
        reconfig_data_format(elu_cb, ones_cb);
#endif
        slope.reserve_back(1);
        tile_regs_acquire();
        // Match the standalone BF16 FPU add and retain its rounded tile in L1.
        add_init(elu_cb, ones_cb);
        add_tiles(elu_cb, ones_cb, elu_index, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, slope_cb);
        tile_regs_release();
        slope.push_back(1);
        slope.wait_front(1);

        output.reserve_back(1);
        tile_regs_acquire();
#ifdef MIXED_ELU_RESULTS
        reconfig_data_format(slope_cb, slope_cb);
#endif
        copy_init(input_cb);
        copy_tile(slope_cb, 0, 0);
#ifdef MIXED_ELU_RESULTS
        reconfig_data_format(elu_cb, elu_cb);
        copy_init(elu_cb);
#endif
        copy_tile(elu_cb, elu_index, 1);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::select_elu_slope, 0, VectorMode::None)));
#ifdef MIXED_ELU_RESULTS
        reconfig_data_format(input_cb, input_cb);
        copy_init(input_cb);
#endif
        copy_tile(input_cb, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, output_cb);
        tile_regs_release();
        output.push_back(1);
        slope.pop_front(1);
        input.pop_front(input_pages);
#ifdef MIXED_ELU_RESULTS
        activation.pop_front(1);
#endif
    }
    ones.pop_front(1);
}
