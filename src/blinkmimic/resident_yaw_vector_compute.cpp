#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <bool Reverse, bool Negative>
void yaw_vector() {
    using namespace sfpi;
    const vInt column = (vConstTileId >> 1) & 7;
#pragma GCC unroll 1
    for (uint32_t band = 0; band < 4; ++band) {
        const uint32_t even = 2 * band;
        const uint32_t odd = even + 1;
        const vFloat c = dst_reg[even];
        const vFloat s = dst_reg[32 + even];
        const vFloat signed_s = Negative ? -s : s;
        const vFloat x = dst_reg[64 + even];
        const vFloat y = dst_reg[64 + odd];
        if constexpr (Reverse) {
            const vFloat gx = dst_reg[96 + even];
            const vFloat gy = dst_reg[96 + odd];
            const vFloat dc = gx * x + gy * y;
            const vFloat ds = gy * x - gx * y;
            const vFloat dx = c * gx + signed_s * gy;
            const vFloat dy = c * gy - signed_s * gx;
            dst_reg[even] = 0.0f;
            dst_reg[odd] = 0.0f;
            dst_reg[32 + even] = 0.0f;
            dst_reg[32 + odd] = 0.0f;
            dst_reg[96 + even] = 0.0f;
            dst_reg[96 + odd] = 0.0f;
            v_if(column == 0) {
                dst_reg[even] = dc;
                dst_reg[32 + even] = Negative ? -ds : ds;
                dst_reg[96 + even] = dx;
                dst_reg[96 + odd] = dy;
            } v_elseif(column == 1) {
                dst_reg[96 + even] = gx;
            } v_endif;
        } else {
            const vFloat rx = c * x - signed_s * y;
            const vFloat ry = c * y + signed_s * x;
            dst_reg[64 + even] = 0.0f;
            dst_reg[64 + odd] = 0.0f;
            v_if(column == 0) {
                dst_reg[64 + even] = rx;
                dst_reg[64 + odd] = ry;
            } v_elseif(column == 1) {
                dst_reg[64 + even] = x;
            } v_endif;
        }
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr bool negative = get_compile_time_arg_val(1);
    constexpr uint32_t in = 0, out = 16;
    constexpr uint32_t inputs = reverse ? 4 : 3;
    constexpr uint32_t outputs = reverse ? 3 : 1;
    const uint32_t count = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t tile = 0; tile < count; ++tile) {
        cb_wait_front(in, inputs);
        cb_reserve_back(out, outputs);
        tile_regs_acquire();
        for (uint32_t field = 0; field < inputs; ++field) {
            copy_tile(in, field, field);
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::yaw_vector<reverse, negative>, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (reverse) {
            pack_tile(0, out);
            pack_tile(1, out);
            pack_tile(3, out);
        } else {
            pack_tile(2, out);
        }
        tile_regs_release();
        cb_push_back(out, outputs);
        cb_pop_front(in, inputs);
    }
}
