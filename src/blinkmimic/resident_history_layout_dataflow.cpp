#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr bool tail_only = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
    constexpr uint32_t bytes = get_compile_time_arg_val(1) ? 4096 : 2048, half = bytes / 2;
    constexpr uint32_t packed_pages = 32, bulk_pages = 31, history = 10;
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2;
        const uint32_t offset = (work % 2) * half;
#ifdef HISTORY_WRITER
        constexpr uint32_t tail_count = reverse ? history : 1;
        cb_wait_front(16, tail_count);
        const uint32_t tail = get_read_ptr(16);
        if constexpr (reverse) {
            for (uint32_t i = 0; i < history; ++i) {
                const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(3 + i), bytes);
                noc_async_write(tail + i * bytes, dest.get_noc_addr(row * 4 + 3, offset), half);
            }
        } else {
            const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(2), bytes);
            noc_async_write(tail, dest.get_noc_addr(tail_only ? row : row * packed_pages + bulk_pages, offset), half);
        }
        noc_async_write_barrier();
        cb_pop_front(16, tail_count);
#else
        const uint32_t staging = tail_only ? 0 : get_write_ptr(8);
        constexpr uint32_t tail_count = reverse ? 1 : history;
        cb_reserve_back(0, tail_count);
        const uint32_t tail = get_write_ptr(0);
        if constexpr (reverse) {
            const auto input = TensorAccessor(args, get_arg_val<uint32_t>(2), bytes);
            for (uint32_t page = 0; page < bulk_pages; ++page) {
                noc_async_read(input.get_noc_addr(row * packed_pages + page, offset),
                               staging + page * half, half);
            }
            noc_async_read(input.get_noc_addr(row * packed_pages + bulk_pages, offset), tail, half);
            noc_async_read_barrier();
            cb_push_back(0, tail_count);
            const auto latent = TensorAccessor(args, get_arg_val<uint32_t>(3), bytes);
            noc_async_write(staging, latent.get_noc_addr(row, offset), half);
            for (uint32_t i = 0; i < history; ++i) {
                const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(4 + i), bytes);
                for (uint32_t page = 0; page < 3; ++page) {
                    noc_async_write(staging + (1 + i * 3 + page) * half,
                                    dest.get_noc_addr(row * 4 + page, offset), half);
                }
            }
        } else {
            if constexpr (!tail_only) {
                const auto latent = TensorAccessor(args, get_arg_val<uint32_t>(2), bytes);
                noc_async_read(latent.get_noc_addr(row, offset), staging, half);
            }
            for (uint32_t i = 0; i < history; ++i) {
                const auto input = TensorAccessor(args, get_arg_val<uint32_t>(3 + i), bytes);
                if constexpr (!tail_only) {
                    for (uint32_t page = 0; page < 3; ++page) {
                        noc_async_read(input.get_noc_addr(row * 4 + page, offset),
                                       staging + (1 + i * 3 + page) * half, half);
                    }
                }
                noc_async_read(input.get_noc_addr(row * 4 + 3, offset), tail + i * bytes, half);
            }
            noc_async_read_barrier();
            cb_push_back(0, tail_count);
            if constexpr (!tail_only) {
                const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(13), bytes);
                for (uint32_t page = 0; page < bulk_pages; ++page) {
                    noc_async_write(staging + page * half, dest.get_noc_addr(row * packed_pages + page, offset), half);
                }
            }
        }
        noc_async_write_barrier();
#endif
    }
}
