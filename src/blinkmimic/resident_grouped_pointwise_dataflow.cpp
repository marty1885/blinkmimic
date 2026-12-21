#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = get_compile_time_arg_val(0);
    constexpr bool scale = get_compile_time_arg_val(1);
    constexpr uint32_t batch = 4;
    constexpr auto args = TensorAccessorArgs<3>();
    const uint32_t segments = get_arg_val<uint32_t>(0);
#ifdef POINTWISE_WRITER
    for (uint32_t k = 0; k < segments; ++k) {
        const uint32_t at = 1 + 3 * k;
        const uint32_t first = get_arg_val<uint32_t>(at);
        const uint32_t stop = first + get_arg_val<uint32_t>(at + 1);
        const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(at + 2), bytes);
        for (uint32_t base = first; base < stop; base += batch) {
            const uint32_t count = std::min<uint32_t>(batch, stop - base);
            cb_wait_front(16, batch);
            const uint32_t address = get_read_ptr(16);
            for (uint32_t i = 0; i < count; ++i) {
                noc_async_write_page(base + i, dst, address + i * bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(16, batch);
        }
    }
#else
    if constexpr (scale) {
        const auto scalar = TensorAccessor(args, get_arg_val<uint32_t>(1), 4096);
        cb_reserve_back(1, 1);
        noc_async_read_page(0, scalar, get_write_ptr(1));
        noc_async_read_barrier();
        cb_push_back(1, 1);
    }
    uint32_t at = 2;
    for (uint32_t k = 0; k < segments; ++k) {
        const uint32_t first = get_arg_val<uint32_t>(at++);
        const uint32_t stop = first + get_arg_val<uint32_t>(at++);
        const uint32_t operands = get_arg_val<uint32_t>(at++);
        for (uint32_t base = first; base < stop; base += batch) {
            const uint32_t count = std::min<uint32_t>(batch, stop - base);
            cb_reserve_back(0, batch * operands);
            const uint32_t address = get_write_ptr(0);
            for (uint32_t operand = 0; operand < operands; ++operand) {
                const auto src = TensorAccessor(args, get_arg_val<uint32_t>(at + operand), bytes);
                for (uint32_t i = 0; i < count; ++i) {
                    noc_async_read_page(base + i, src, address + (operand * batch + i) * bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(0, batch * operands);
        }
        at += operands;
    }
#endif
}
