#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t input_bytes = 2048;
#ifdef ELU_BF16_ACTIVATION
    constexpr uint32_t activation_bytes = 2048;
#else
    constexpr uint32_t activation_bytes = 1088;
#endif
    constexpr auto input_args = TensorAccessorArgs<0>();
    constexpr auto activation_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
#ifdef ELU_WRITER
    constexpr auto output_args = TensorAccessorArgs<activation_args.next_compile_time_args_offset()>();
    const auto tensor = TensorAccessor(output_args, get_arg_val<uint32_t>(2), input_bytes);
    for (uint32_t page = first; page < first + count; ++page) {
        cb_wait_front(16, 1);
        noc_async_write_page(page, tensor, get_read_ptr(16));
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
#else
    const auto tensor = TensorAccessor(input_args, get_arg_val<uint32_t>(2), input_bytes);
    const auto activation = TensorAccessor(activation_args, get_arg_val<uint32_t>(3), activation_bytes);
    for (uint32_t page = first; page < first + count; ++page) {
        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        noc_async_read_page(page, tensor, get_write_ptr(0));
        noc_async_read_page(page, activation, get_write_ptr(1));
        noc_async_read_barrier();
        cb_push_back(0, 1);
        cb_push_back(1, 1);
    }
#endif
}
