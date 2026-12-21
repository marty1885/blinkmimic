#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t k = get_compile_time_arg_val(1);
    constexpr uint32_t n = get_compile_time_arg_val(2);
    constexpr uint32_t l1_low = get_compile_time_arg_val(3);
    constexpr uint32_t l1_high = get_compile_time_arg_val(4);
    constexpr uint32_t schedule = get_compile_time_arg_val(5);
    constexpr bool accumulate = get_compile_time_arg_val(6);
    auto is_l1 = [](uint32_t i) {
        return i < 32 ? ((l1_low >> i) & 1u) : ((l1_high >> (i - 32)) & 1u);
    };
    constexpr bool whole = schedule == 1;
    constexpr bool row = schedule == 2;
    constexpr uint32_t cells = whole ? m * n : row ? n : 1;
    constexpr uint32_t groups = m * n / cells;
    constexpr auto dram_args = TensorAccessorArgs<7>();
    constexpr auto l1_args = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();
    constexpr uint32_t bytes = 4096;
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t end = start + get_arg_val<uint32_t>(1);

#ifndef PRODUCT_WRITER
    auto read = [&](uint32_t index, uint32_t tile, uint32_t destination) {
        const uint32_t address = get_arg_val<uint32_t>(2 + index);
        if (is_l1(index)) {
            const auto input = TensorAccessor(l1_args, address, bytes);
            noc_async_read_page(tile, input, destination);
        } else {
            const auto input = TensorAccessor(dram_args, address, bytes);
            noc_async_read_page(tile, input, destination);
        }
    };
#endif

    for (uint32_t i = start; i < end; ++i) {
        const uint32_t tile = i / groups;
        const uint32_t first = (i % groups) * cells;
        const uint32_t last = first + cells;
#ifdef PRODUCT_WRITER
        cb_wait_front(16, cells);
        for (uint32_t cell = first; cell < last; ++cell) {
            const uint32_t address = get_arg_val<uint32_t>(2 + cell);
            const uint32_t src = get_read_ptr(16) + (cell - first) * bytes;
            if (is_l1(m * k + k * n + cell)) {
                const auto output = TensorAccessor(l1_args, address, bytes);
                noc_async_write_page(tile, output, src);
            } else {
                const auto output = TensorAccessor(dram_args, address, bytes);
                noc_async_write_page(tile, output, src);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(16, cells);
#else
        constexpr uint32_t operands = whole ? m * k + k * n : row ? k + k * n : 2 * k;
        constexpr uint32_t input_tiles = operands + (accumulate ? cells : 0);
        cb_reserve_back(0, input_tiles);
        const uint32_t l1 = get_write_ptr(0);
        if constexpr (whole) {
            for (uint32_t input = 0; input < operands; ++input) {
                read(input, tile, l1 + input * bytes);
            }
        } else if constexpr (row) {
            const uint32_t matrix_row = first / n;
            for (uint32_t j = 0; j < k; ++j) {
                read(matrix_row * k + j, tile, l1 + j * bytes);
            }
            for (uint32_t j = 0; j < k * n; ++j) {
                read(m * k + j, tile, l1 + (k + j) * bytes);
            }
        } else {
            const uint32_t matrix_row = first / n;
            const uint32_t col = first % n;
            for (uint32_t j = 0; j < k; ++j) {
                read(matrix_row * k + j, tile, l1 + (2 * j) * bytes);
                read(m * k + j * n + col, tile, l1 + (2 * j + 1) * bytes);
            }
        }
        if constexpr (accumulate) {
            constexpr uint32_t extra = 2 + m * k + k * n;
            const uint32_t mask = get_arg_val<uint32_t>(extra);
            for (uint32_t cell = first; cell < last; ++cell) {
                if ((mask >> cell) & 1u) {
                    const auto tensor = TensorAccessor(dram_args, get_arg_val<uint32_t>(extra + 1 + cell), bytes);
                    noc_async_read_page(tile, tensor, l1 + (operands + cell - first) * bytes);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, input_tiles);
#endif
    }
}
