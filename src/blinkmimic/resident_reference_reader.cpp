#include "api/dataflow/dataflow_api.h"

#include <algorithm>

void kernel_main() {
    constexpr uint32_t index_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t burst = get_compile_time_arg_val(2);
    constexpr auto table_args = TensorAccessorArgs<3>();
    constexpr auto index_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto output_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(0), row_bytes);
    const auto indices = TensorAccessor(index_args, get_arg_val<uint32_t>(1), index_bytes);
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(2), row_bytes);
    const uint32_t start = get_arg_val<uint32_t>(3);
    const uint32_t end = start + get_arg_val<uint32_t>(4);
    const uint32_t index_l1 = get_write_ptr(0);
    const uint32_t row_l1 = get_write_ptr(1);
    // DRAM row indices are uint32 sticks. Read this core's index interval
    // from a 64-byte aligned address instead of broadcasting the entire list.
    const uint32_t aligned_start = start & ~15u;
    noc_async_read(indices.get_noc_addr(0) + aligned_start * sizeof(uint32_t),
                   index_l1, (end - aligned_start) * sizeof(uint32_t));
    noc_async_read_barrier();
    const auto* ids = reinterpret_cast<volatile const uint32_t*>(index_l1);

    for (uint32_t row = start; row < end; row += burst) {
        const uint32_t count = std::min(burst, end - row);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read_page(ids[row + i - aligned_start], table, row_l1 + i * row_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_write_page(row + i, output, row_l1 + i * row_bytes);
        }
        noc_async_write_barrier();
    }
}
