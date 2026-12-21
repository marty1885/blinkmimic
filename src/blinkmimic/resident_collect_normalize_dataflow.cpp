#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 4096, columns = 32;
    constexpr auto layout = TensorAccessorArgs<0>();
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t column = get_arg_val<uint32_t>(2);
#ifdef NORMALIZE_WRITER
    const auto output = TensorAccessor(layout, get_arg_val<uint32_t>(3), bytes);
    for (uint32_t row = start; row < start + count; ++row) {
        cb_wait_front(16, 1);
        noc_async_write_page(row * columns + column, output, get_read_ptr(16));
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
#else
    const auto input = TensorAccessor(layout, get_arg_val<uint32_t>(3), bytes);
    const uint32_t source = column ? column - 1 : 0;
    const uint32_t stride = column ? columns - 1 : 1;
    if (column) {
        const auto center = TensorAccessor(layout, get_arg_val<uint32_t>(4), bytes);
        const auto inverse = TensorAccessor(layout, get_arg_val<uint32_t>(5), bytes);
        cb_reserve_back(1, 2);
        const uint32_t pointer = get_write_ptr(1);
        noc_async_read_page(source, center, pointer);
        noc_async_read_page(source, inverse, pointer + bytes);
        noc_async_read_barrier();
        cb_push_back(1, 2);
    }
    for (uint32_t row = start; row < start + count; ++row) {
        cb_reserve_back(0, 1);
        noc_async_read_page(row * stride + source, input, get_write_ptr(0));
        noc_async_read_barrier();
        cb_push_back(0, 1);
    }
#endif
}
