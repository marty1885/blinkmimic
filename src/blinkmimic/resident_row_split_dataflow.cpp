#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t pages_per_piece = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = 8;
    constexpr uint32_t buffer = 0;
    constexpr auto layout = TensorAccessorArgs<2>();
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = begin + get_arg_val<uint32_t>(1);
#ifndef ROW_SPLIT_WRITER
    const auto source = TensorAccessor(layout, get_arg_val<uint32_t>(2), page_bytes);
#endif
    for (uint32_t block = begin; block < end; block += chunk) {
        const uint32_t valid = end - block < chunk ? end - block : chunk;
#ifdef ROW_SPLIT_WRITER
        cb_wait_front(buffer, chunk);
        const uint32_t scratch = get_read_ptr(buffer);
        for (uint32_t i = 0; i < valid; ++i) {
            const uint32_t idx = block + i;
            const auto target = TensorAccessor(layout, get_arg_val<uint32_t>(2 + idx / pages_per_piece), page_bytes);
            noc_async_write_page(idx % pages_per_piece, target, scratch + page_bytes * i);
        }
        noc_async_write_barrier();
        cb_pop_front(buffer, chunk);
#else
        cb_reserve_back(buffer, chunk);
        const uint32_t scratch = get_write_ptr(buffer);
        for (uint32_t i = 0; i < valid; ++i) {
            noc_async_read_page(block + i, source, scratch + page_bytes * i);
        }
        noc_async_read_barrier();
        cb_push_back(buffer, chunk);
#endif
    }
}
