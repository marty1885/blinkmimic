#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t columns = get_compile_time_arg_val(1);
    constexpr uint32_t block = 4, tile_bytes = 4096;
    constexpr auto layout = TensorAccessorArgs<2>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const auto tensor = TensorAccessor(layout, get_arg_val<uint32_t>(2), tile_bytes);
#ifndef MASKED_LOSS_WRITER
    const auto masks = TensorAccessor(layout, get_arg_val<uint32_t>(3), tile_bytes);
    const auto scales = TensorAccessor(layout, get_arg_val<uint32_t>(4), tile_bytes);
    cb_reserve_back(2, columns);
    const uint32_t scale_base = get_write_ptr(2);
    for (uint32_t i = 0; i < columns; ++i) {
        noc_async_read_page(i, scales, scale_base + i * tile_bytes);
    }
    if constexpr (reverse) {
        const auto upstream = TensorAccessor(layout, get_arg_val<uint32_t>(5), tile_bytes);
        cb_reserve_back(3, 1);
        noc_async_read_page(0, upstream, get_write_ptr(3));
    }
    noc_async_read_barrier();
    cb_push_back(2, columns);
    if constexpr (reverse) {
        cb_push_back(3, 1);
    }
#endif
    for (uint32_t start = 0; start < count; start += block) {
        const uint32_t n = count - start < block ? count - start : block;
#ifdef MASKED_LOSS_WRITER
        cb_wait_front(16, block);
        const uint32_t base = get_read_ptr(16);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(first + start + i, tensor, base + i * tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(16, block);
#else
        cb_reserve_back(0, block);
        cb_reserve_back(1, block);
        const uint32_t values = get_write_ptr(0), weights = get_write_ptr(1);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t tile = first + start + i;
            noc_async_read_page(tile, tensor, values + i * tile_bytes);
            noc_async_read_page(tile / columns, masks, weights + i * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, block);
        cb_push_back(1, block);
#endif
    }
}
