#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t fields = get_compile_time_arg_val(0);
    constexpr uint32_t pages = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    constexpr uint32_t bytes = 4096, half = 2048;
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2, offset = (work % 2) * half;
#ifdef CONCAT_WRITER
        const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(2), bytes);
        cb_wait_front(16, pages);
        const uint32_t base = get_read_ptr(16);
        for (uint32_t page = 0; page < pages; ++page) {
            noc_async_write(base + page * bytes, dest.get_noc_addr(row * pages + page, offset), half);
        }
        noc_async_write_barrier();
        cb_pop_front(16, pages);
#else
        cb_reserve_back(0, pages);
        const uint32_t base = get_write_ptr(0);
        uint32_t index = 0;
        for (uint32_t field = 0; field < fields; ++field) {
            const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + field * 2), bytes);
            const uint32_t width = get_arg_val<uint32_t>(3 + field * 2);
            for (uint32_t page = 0; page < width; ++page, ++index) {
                noc_async_read(src.get_noc_addr(row * width + page, offset), base + index * bytes, half);
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, pages);
#endif
    }
}
