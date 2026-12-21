#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 2048, chunk = 8;
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t end = first + get_arg_val<uint32_t>(1);
#ifdef HEADING_WRITER
    constexpr auto input_accessor = TensorAccessorArgs<2>();
    constexpr auto grad_accessor = TensorAccessorArgs<input_accessor.next_compile_time_args_offset()>();
    constexpr auto output_accessor = TensorAccessorArgs<grad_accessor.next_compile_time_args_offset()>();
    const auto output = TensorAccessor(output_accessor, get_arg_val<uint32_t>(2), bytes);
#else
    constexpr auto input_accessor = TensorAccessorArgs<1>();
    constexpr auto grad_accessor = TensorAccessorArgs<input_accessor.next_compile_time_args_offset()>();
    const auto saved = TensorAccessor(input_accessor, get_arg_val<uint32_t>(2), bytes);
    const auto gradient = TensorAccessor(grad_accessor, get_arg_val<uint32_t>(3), bytes);
#endif
    for (uint32_t block = first; block < end; block += chunk) {
        const uint32_t live = end - block < chunk ? end - block : chunk;
#ifdef HEADING_WRITER
        cb_wait_front(16, chunk);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t i = 0; i < live; ++i) {
            noc_async_write_page(block + i, output, src + i * bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(16, chunk);
#else
        cb_reserve_back(0, 2 * chunk);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t i = 0; i < live; ++i) {
            noc_async_read_page(block + i, saved, dst + 2 * i * bytes);
            noc_async_read_page(block + i, gradient, dst + (2 * i + 1) * bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, 2 * chunk);
#endif
    }
}
