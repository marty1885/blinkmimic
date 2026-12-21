#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 4096;
    constexpr uint32_t scalar_count = get_compile_time_arg_val(0);
    constexpr bool mixed = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const uint32_t segments = get_arg_val<uint32_t>(0);
#ifndef ADAM_WRITER
    cb_reserve_back(1, scalar_count);
    const uint32_t scalars = get_write_ptr(1);
    for (uint32_t i = 0; i < scalar_count; ++i) {
        const auto tensor = TensorAccessor(args, get_arg_val<uint32_t>(1 + i), bytes);
        noc_async_read_page(0, tensor, scalars + i * bytes);
    }
    noc_async_read_barrier();
    cb_push_back(1, scalar_count);
#endif
    for (uint32_t segment = 0; segment < segments; ++segment) {
        const uint32_t base = 1 + scalar_count + 7 * segment;
        const uint32_t start = get_arg_val<uint32_t>(base), count = get_arg_val<uint32_t>(base + 1);
        const auto w = TensorAccessor(args, get_arg_val<uint32_t>(base + 2), bytes);
        const auto m = TensorAccessor(args, get_arg_val<uint32_t>(base + 4), bytes);
        const auto v = TensorAccessor(args, get_arg_val<uint32_t>(base + 5), bytes);
#ifndef ADAM_WRITER
        const bool narrow = mixed && get_arg_val<uint32_t>(base + 6);
        const auto g = TensorAccessor(args, get_arg_val<uint32_t>(base + 3), narrow ? 2048 : bytes);
#endif
        for (uint32_t tile = start; tile < start + count; ++tile) {
#ifdef ADAM_WRITER
            cb_wait_front(16, 3);
            const uint32_t src = get_read_ptr(16);
            noc_async_write_page(tile, w, src);
            noc_async_write_page(tile, m, src + bytes);
            noc_async_write_page(tile, v, src + 2 * bytes);
            noc_async_write_barrier();
            cb_pop_front(16, 3);
#else
            cb_reserve_back(0, 4);
            const uint32_t dst = get_write_ptr(0);
            noc_async_read_page(tile, w, dst);
            if (narrow) {
                cb_reserve_back(2, 1);
                noc_async_read_page(tile, g, get_write_ptr(2));
            } else {
                noc_async_read_page(tile, g, dst + bytes);
            }
            noc_async_read_page(tile, m, dst + 2 * bytes);
            noc_async_read_page(tile, v, dst + 3 * bytes);
            noc_async_read_barrier();
            cb_push_back(0, 4);
            if (narrow) {
                cb_push_back(2, 1);
            }
#endif
        }
    }
}
