#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t bytes = 2048, columns = 8;
    constexpr auto first = TensorAccessorArgs<0>();
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);
#ifdef DECODER_ADJOINT_WRITER
    const auto output = TensorAccessor(first, get_arg_val<uint32_t>(2), bytes);
    for (uint32_t row = start; row < start + 4; ++row) {
        cb_wait_front(16, 1);
        noc_async_write_page(row * columns + column, output, get_read_ptr(16));
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
#else
    constexpr auto second = TensorAccessorArgs<first.next_compile_time_args_offset()>();
    constexpr auto third = TensorAccessorArgs<second.next_compile_time_args_offset()>();
    const auto gradient = TensorAccessor(first, get_arg_val<uint32_t>(2), bytes);
    const auto weights = TensorAccessor(second, get_arg_val<uint32_t>(3), bytes);
    const auto activation = TensorAccessor(third, get_arg_val<uint32_t>(4), bytes);
    cb_reserve_back(1, 1);
    noc_async_read_page(column, weights, get_write_ptr(1));
    noc_async_read_barrier();
    cb_push_back(1, 1);
    for (uint32_t row = start; row < start + 4; ++row) {
        cb_reserve_back(0, 1);
        cb_reserve_back(4, 1);
        noc_async_read_page(row, gradient, get_write_ptr(0));
        noc_async_read_page(row * columns + column, activation, get_write_ptr(4));
        {
            DeviceZoneScopedN("decoder-dx-operand-read");
            noc_async_read_barrier();
        }
        cb_push_back(0, 1);
        cb_push_back(4, 1);
    }
#endif
}
