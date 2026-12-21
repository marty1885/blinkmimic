#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t k = get_compile_time_arg_val(1);
    constexpr uint32_t n = get_compile_time_arg_val(2);
    constexpr uint32_t schedule = get_compile_time_arg_val(3);
    constexpr bool accumulate = get_compile_time_arg_val(4);
    constexpr bool whole = schedule == 1;
    constexpr bool row = schedule == 2;
    constexpr bool grouped = whole || row;
    constexpr uint32_t operands = whole ? m * k + k * n : row ? k + k * n : 2 * k;
    constexpr uint32_t cells = whole ? m * n : row ? n : 1;
    constexpr uint32_t input_tiles = operands + (accumulate ? cells : 0);
    constexpr uint32_t groups = m * n / cells;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t mask = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_out = 16;
    CircularBuffer input(cb_in);
    CircularBuffer output(cb_out);
    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);

    for (uint32_t i = 0; i < count; ++i) {
        input.wait_front(input_tiles);
        output.reserve_back(cells);
        for (uint32_t cell = 0; cell < cells; ++cell) {
            const uint32_t ai = whole ? (cell / n) * k : 0;
            const uint32_t bi = grouped ? (whole ? m * k : k) + cell % n : 1;
            tile_regs_acquire();

            copy_tile(cb_in, ai, 0);
            copy_tile(cb_in, bi, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 2);
            for (uint32_t j = 1; j < k; ++j) {
                copy_tile(cb_in, grouped ? ai + j : 2 * j, 0);
                copy_tile(cb_in, grouped ? bi + j * n : 2 * j + 1, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                add_binary_tile_init();
                add_binary_tile(2, 0, 2);
            }

            if constexpr (accumulate) {
                const uint32_t output_index = ((start + i) % groups) * cells + cell;
                if ((mask >> output_index) & 1u) {
                    copy_tile(cb_in, operands + cell, 0);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 2);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, cb_out);
            tile_regs_release();
        }
        output.push_back(cells);
        input.pop_front(input_tiles);
    }
}
