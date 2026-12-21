#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <uint32_t Inner, uint32_t Destination>
inline void static_product(uint32_t first, uint32_t second, uint32_t third) {
    const sfpi::vFloat w0 = sfpi::as<sfpi::vFloat>(sfpi::vUInt(first));
    const sfpi::vFloat w1 = sfpi::as<sfpi::vFloat>(sfpi::vUInt(second));
    const sfpi::vFloat w2 = sfpi::as<sfpi::vFloat>(sfpi::vUInt(third));
    for (uint32_t i = 0; i < 16; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const sfpi::vFloat x = sfpi::dst_reg[lane];
            sfpi::vFloat dot = x * w0;
            if constexpr (Inner == 3) {
                const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat z = sfpi::dst_reg[lane + 64];
                dot = dot + y * w1;
                dot = dot + z * w2;
            }
            sfpi::dst_reg[lane + 32 * Destination] = dot;
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

template <uint32_t Inner, uint32_t Columns, uint32_t Column>
void multiply_column(uint32_t start) {
    const uint32_t w0 = get_arg_val<uint32_t>(start + Column);
    const uint32_t w1 = Inner == 3 ? get_arg_val<uint32_t>(start + Columns + Column) : 0;
    const uint32_t w2 = Inner == 3 ? get_arg_val<uint32_t>(start + 2 * Columns + Column) : 0;
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::static_product<Inner, 3 + Column>, 0, VectorMode::RC_custom, w0, w1, w2)));
}

void kernel_main() {
    constexpr uint32_t inner = get_compile_time_arg_val(0);
    constexpr uint32_t columns = get_compile_time_arg_val(1);
    constexpr uint32_t pages_per_body = get_compile_time_arg_val(2);
    constexpr uint32_t in = 0;
    constexpr uint32_t out = 16;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    CircularBuffer input(in);
    CircularBuffer output(out);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

    for (uint32_t tile = start; tile < start + count; ++tile) {
        const uint32_t weights = 2 + tile / pages_per_body * inner * columns;
        input.wait_front(3 * inner);
        output.reserve_back(3 * columns);
        for (uint32_t row = 0; row < 3; ++row) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < inner; ++k) {
                copy_tile(in, row * inner + k, k);
            }
            multiply_column<inner, columns, 0>(weights);
            if constexpr (columns == 3) {
                multiply_column<inner, columns, 1>(weights);
                multiply_column<inner, columns, 2>(weights);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t column = 0; column < columns; ++column) {
                pack_tile(3 + column, out);
            }
            tile_regs_release();
        }
        output.push_back(3 * columns);
        input.pop_front(3 * inner);
    }
}
