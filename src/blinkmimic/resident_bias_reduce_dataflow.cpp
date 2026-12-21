#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t columns = get_compile_time_arg_val(0);
    constexpr auto layout = TensorAccessorArgs<1>();
    const uint32_t address = get_arg_val<uint32_t>(0);
#ifdef WRITE_BIAS_PARTIAL
    constexpr uint32_t row_bytes = 32 * 4;
    const uint32_t band = get_arg_val<uint32_t>(1);
    const uint32_t column = get_arg_val<uint32_t>(2);
    const auto output = TensorAccessor(layout, address, columns * row_bytes);
    cb_wait_front(16, 1);
    const uint32_t source = get_read_ptr(16);
    // A reduced tile stores its 32 values in the first rows of its two top faces.
    noc_async_write(source, output.get_noc_addr(band, column * row_bytes), row_bytes / 2);
    noc_async_write(source + 1024, output.get_noc_addr(band, column * row_bytes + row_bytes / 2), row_bytes / 2);
    noc_async_write_barrier();
    cb_pop_front(16, 1);
#else
    constexpr uint32_t bytes = 2048, batch = 8;
    const auto input = TensorAccessor(layout, address, bytes);
    const uint32_t column = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    for (uint32_t first = 0; first < rows; first += batch) {
        const uint32_t count = rows - first < batch ? rows - first : batch;
        cb_reserve_back(0, count);
        const uint32_t target = get_write_ptr(0);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read_page((start + first + i) * columns + column, input, target + i * bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, count);
    }
#endif
}
