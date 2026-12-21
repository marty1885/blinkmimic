#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void rotate_xy() {
    using namespace sfpi;
    for (uint32_t i = 0; i < 32; ++i) {
        const vFloat x = vFloat(dst_reg[64 + i]) - vFloat(dst_reg[128 + i]);
        const vFloat y = vFloat(dst_reg[96 + i]) - vFloat(dst_reg[160 + i]);
        const vFloat c = dst_reg[192 + i], s = dst_reg[224 + i];
        dst_reg[64 + i] = c * x - s * y;
        dst_reg[96 + i] = c * y + s * x;
    }
}

void xy_error() {
    using namespace sfpi;
    for (uint32_t i = 0; i < 32; ++i) {
        dst_reg[i] = vFloat(dst_reg[128 + i]) + vFloat(dst_reg[64 + i]) - vFloat(dst_reg[i]);
        dst_reg[32 + i] = vFloat(dst_reg[160 + i]) + vFloat(dst_reg[96 + i]) - vFloat(dst_reg[32 + i]);
    }
}

void z_error() {
    using namespace sfpi;
    for (uint32_t i = 0; i < 32; ++i) {
        const vFloat reference = dst_reg[32 + i], root = dst_reg[64 + i];
        dst_reg[i] = root + (reference - root) - vFloat(dst_reg[i]);
    }
}

void error_adjoint() {
    using namespace sfpi;
    for (uint32_t i = 0; i < 32; ++i) {
        const vFloat x = vFloat(dst_reg[64 + i]) - vFloat(dst_reg[128 + i]);
        const vFloat y = vFloat(dst_reg[96 + i]) - vFloat(dst_reg[160 + i]);
        const vFloat gx = dst_reg[i], gy = dst_reg[32 + i];
        dst_reg[64 + i] = gx * x + gy * y;
        dst_reg[96 + i] = gy * x - gx * y;
        dst_reg[i] = -gx;
        dst_reg[32 + i] = -gy;
        dst_reg[192 + i] = -vFloat(dst_reg[192 + i]);
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t in = 0, out = 16;
    constexpr uint32_t inputs = reverse ? 7 : 13;
    constexpr uint32_t outputs = reverse ? 5 : 3;
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    for (uint32_t tile = 0; tile < count; ++tile) {
        cb_wait_front(in, inputs);
        cb_reserve_back(out, outputs);
        tile_regs_acquire();
        if constexpr (reverse) {
            for (uint32_t field = 0; field < inputs; ++field) {
                copy_tile(in, field, field);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::error_adjoint, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out);
            pack_tile(1, out);
            pack_tile(6, out);
            pack_tile(2, out);
            pack_tile(3, out);
            tile_regs_release();
        } else {
            copy_tile(in, 2, 0);
            copy_tile(in, 5, 1);
            copy_tile(in, 8, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::z_error, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out, 2);
            tile_regs_release();
            tile_regs_acquire();
            copy_tile(in, 0, 0);
            copy_tile(in, 1, 1);
            copy_tile(in, 3, 2);
            copy_tile(in, 4, 3);
            copy_tile(in, 6, 4);
            copy_tile(in, 7, 5);
            copy_tile(in, 11, 6);
            copy_tile(in, 12, 7);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rotate_xy, 0, VectorMode::None)));
            copy_tile(in, 9, 4);
            copy_tile(in, 10, 5);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::xy_error, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, out, 0);
            pack_tile<true>(1, out, 1);
            tile_regs_release();
        }
        cb_push_back(out, outputs);
        cb_pop_front(in, inputs);
    }
}
