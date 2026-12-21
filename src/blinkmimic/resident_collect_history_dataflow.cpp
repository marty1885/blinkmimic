#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 4096, half = bytes / 2;
    constexpr auto layout = TensorAccessorArgs<0>();
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto history = TensorAccessor(layout, get_arg_val<uint32_t>(2), bytes);
#ifndef HISTORY_WRITER
    const auto observation = TensorAccessor(layout, get_arg_val<uint32_t>(3), bytes);
#endif
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2, offset = (work % 2) * half;
#ifdef HISTORY_WRITER
        cb_wait_front(16, 31);
        const uint32_t pointer = get_read_ptr(16);
        for (uint32_t tile = 0; tile < 31; ++tile) {
            noc_async_write(pointer + tile * bytes, history.get_noc_addr(row * 31 + tile, offset), half);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 31);
#else
        // Read the entire row band before the writer updates it in place.
        cb_reserve_back(0, 35);
        const uint32_t pointer = get_write_ptr(0);
        for (uint32_t tile = 0; tile < 31; ++tile) {
            noc_async_read(history.get_noc_addr(row * 31 + tile, offset), pointer + tile * bytes, half);
        }
        for (uint32_t tile = 0; tile < 4; ++tile) {
            noc_async_read(observation.get_noc_addr(row * 4 + tile, offset), pointer + (31 + tile) * bytes, half);
        }
        noc_async_read_barrier();
        cb_push_back(0, 35);
#endif
    }
}
