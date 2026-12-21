#include <limits>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
void normalized_silu_adjoint() {
    using namespace sfpi;
#pragma GCC unroll 2
    for (uint32_t d = 0; d < 32; ++d) {
        vFloat x = dst_reg[d];
        // Use the tail approximation beyond the normalized activation range.
        vFloat a = abs(x);
        v_if(a > 32.0f) { a = 32.0f; } v_endif;
        const vFloat t = -a * 1.4426950216293335f;
        const vFloat integer = t + 12582912.0f;
        const vInt exponent = as<vInt>(integer) - 1262485504;
        const vFloat fraction = t - (integer - 12582912.0f);
        vFloat e = 0.00958237424492836f;
        e = e * fraction + 0.05590646713972092f;
        e = e * fraction + 0.24024108052253723f;
        e = e * fraction + 0.6931241750717163f;
        e = e * fraction + 1.0f;
        e = setexp(e, exexp(e, ExponentMode::Biased) + exponent);
        const vFloat denominator = e + 1.0f;
        vFloat p = denominator * -0.5f + 1.4571068286895752f;
        p = p * (-denominator * p + 2.0f);
        p = p * (-denominator * p + 2.0f);
        v_if(e < 2.9802322387695312e-08f) { p = 1.0f; } v_endif;
        const vFloat n = e * p;
        vFloat s = p;
        vFloat complement = n;
        v_if(x < 0.0f) {
            s = n;
            complement = p;
        } v_endif;
        vFloat y = convert<vFloat16b>(dst_reg[32 + d] * (s * (1.0f + complement * x)), RoundMode::Nearest);
        v_if(x < -32.0f) { y = 0.0f; }
        v_elseif(x > 32.0f) { y = dst_reg[32 + d]; } v_endif;
        const vUInt raw = dst_reg[d].mode<::sfpi::DataLayout::U16>();
        v_if((raw & 0x00ff) == 0x00ff) { y = std::numeric_limits<float>::quiet_NaN(); } v_endif;
        dst_reg[d] = y;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t in = 0, out = 16, chunk = 8;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(in), output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t first = 0; first < count; first += chunk) {
        const uint32_t live = count - first < chunk ? count - first : chunk;
        input.wait_front(2 * chunk);
        output.reserve_back(chunk);
        for (uint32_t i = 0; i < live; ++i) {
            tile_regs_acquire();
            copy_tile(in, 2 * i, 0);
            copy_tile(in, 2 * i + 1, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                ckernel::sfpu::normalized_silu_adjoint, 0, VectorMode::None)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out);
            tile_regs_release();
        }
        output.push_back(chunk);
        input.pop_front(2 * chunk);
    }
}
