#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr auto accessor = TensorAccessorArgs<2>();
    constexpr uint32_t bytes = get_compile_time_arg_val(1) ? 4096 : 2048, half = bytes / 2;
    constexpr uint32_t packed_width = 32, pieces = 11, history_pages = 41;
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2, offset = (work % 2) * half;
#ifdef HISTORY_WRITER
        constexpr uint32_t pages = reverse ? history_pages : packed_width;
        cb_wait_front(16, pages);
        const uint32_t ptr = get_read_ptr(16);
        if constexpr (reverse) {
            for (uint32_t item = 0; item < pieces; ++item) {
                const uint32_t width = item == 0 ? 1 : 4;
                const uint32_t begin = item == 0 ? 0 : 1 + (item - 1) * 4;
                const auto dest = TensorAccessor(accessor, get_arg_val<uint32_t>(2 + item), bytes);
                for (uint32_t i = 0; i < width; ++i) {
                    noc_async_write(ptr + (begin + i) * bytes, dest.get_noc_addr(row * width + i, offset), half);
                }
            }
        } else {
            const auto dest = TensorAccessor(accessor, get_arg_val<uint32_t>(2), bytes);
            for (uint32_t i = 0; i < pages; ++i) {
                noc_async_write(ptr + i * bytes, dest.get_noc_addr(row * pages + i, offset), half);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(16, pages);
#else
        constexpr uint32_t pages = reverse ? packed_width : history_pages;
        cb_reserve_back(0, pages);
        const uint32_t ptr = get_write_ptr(0);
        if constexpr (reverse) {
            const auto src = TensorAccessor(accessor, get_arg_val<uint32_t>(2), bytes);
            for (uint32_t i = 0; i < pages; ++i) {
                noc_async_read(src.get_noc_addr(row * pages + i, offset), ptr + i * bytes, half);
            }
        } else {
            for (uint32_t item = 0; item < pieces; ++item) {
                const uint32_t width = item == 0 ? 1 : 4;
                const uint32_t begin = item == 0 ? 0 : 1 + (item - 1) * 4;
                const auto src = TensorAccessor(accessor, get_arg_val<uint32_t>(2 + item), bytes);
                for (uint32_t i = 0; i < width; ++i) {
                    noc_async_read(src.get_noc_addr(row * width + i, offset), ptr + (begin + i) * bytes, half);
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, pages);
#endif
    }
}
