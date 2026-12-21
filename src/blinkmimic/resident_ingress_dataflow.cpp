#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 4096, half = bytes / 2;
    constexpr auto layout = TensorAccessorArgs<0>();
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
#ifdef INGRESS_WRITER
    constexpr uint32_t widths[] = {2, 3, 3, 1, 9};
    constexpr uint32_t output_pages = 18;
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2, offset = (work % 2) * half;
        cb_wait_front(16, output_pages);
        uint32_t pointer = get_read_ptr(16);
        for (uint32_t field = 0; field < 5; ++field) {
            const auto tensor = TensorAccessor(layout, get_arg_val<uint32_t>(field + 2), bytes);
            for (uint32_t column = 0; column < widths[field]; ++column) {
                noc_async_write(pointer, tensor.get_noc_addr(row * widths[field] + column, offset), half);
                pointer += bytes;
            }
        }
        noc_async_write_barrier();
        cb_pop_front(16, output_pages);
    }
#else
    const auto input = TensorAccessor(layout, get_arg_val<uint32_t>(2), bytes);
    const auto center = TensorAccessor(layout, get_arg_val<uint32_t>(3), bytes);
    const auto inverse = TensorAccessor(layout, get_arg_val<uint32_t>(4), bytes);
    cb_reserve_back(1, 4);
    const uint32_t constants = get_write_ptr(1);
    for (uint32_t tile = 0; tile < 2; ++tile) {
        // The first sixteen rows hold the same constants as the second half.
        noc_async_read(center.get_noc_addr(tile), constants + tile * bytes, half);
        noc_async_read(inverse.get_noc_addr(tile), constants + (tile + 2) * bytes, half);
    }
    noc_async_read_barrier();
    cb_push_back(1, 4);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2, offset = (work % 2) * half;
        cb_reserve_back(0, 8);
        const uint32_t pointer = get_write_ptr(0);
        for (uint32_t tile = 0; tile < 8; ++tile) {
            noc_async_read(input.get_noc_addr(row * 8 + tile, offset), pointer + tile * bytes, half);
        }
        noc_async_read_barrier();
        cb_push_back(0, 8);
    }
#endif
}
