#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 4096, half = bytes / 2;
#ifdef HEADING_WRITER
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    constexpr auto accessor = TensorAccessorArgs<6>();
#else
    constexpr uint32_t pages = get_compile_time_arg_val(1);
    constexpr uint32_t stride = get_compile_time_arg_val(2);
    constexpr uint32_t first = get_compile_time_arg_val(3);
    constexpr uint32_t carries = get_compile_time_arg_val(4);
    constexpr auto accessor = TensorAccessorArgs<5>();
#endif
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2, offset = (work % 2) * half;
#ifdef HEADING_WRITER
        cb_wait_front(16, pages);
        const uint32_t ptr = get_read_ptr(16);
        for (uint32_t i = 0; i < pages; ++i) {
            const auto output = TensorAccessor(accessor, get_arg_val<uint32_t>(2 + i), bytes);
            noc_async_write(ptr + i * bytes, output.get_noc_addr(row, offset), half);
        }
        noc_async_write_barrier();
        cb_pop_front(16, pages);
#else
        cb_reserve_back(0, pages + carries);
        const uint32_t ptr = get_write_ptr(0);
        const auto input = TensorAccessor(accessor, get_arg_val<uint32_t>(2), bytes);
        for (uint32_t i = 0; i < pages; ++i) {
            noc_async_read(input.get_noc_addr(row * stride + first + i, offset), ptr + i * bytes, half);
        }
        for (uint32_t i = 0; i < carries; ++i) {
            const auto prior = TensorAccessor(accessor, get_arg_val<uint32_t>(3 + i), bytes);
            noc_async_read(prior.get_noc_addr(row, offset), ptr + (pages + i) * bytes, half);
        }
        noc_async_read_barrier();
        cb_push_back(0, pages + carries);
#endif
    }
}
