#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t constants = get_compile_time_arg_val(1);
    constexpr uint32_t fp32_bytes = 4096;
    constexpr uint32_t out_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t block = 8;
    constexpr auto args = TensorAccessorArgs<3>();
    const uint32_t tensor = get_arg_val<uint32_t>(0);
    const uint32_t jobs = get_arg_val<uint32_t>(1);
#ifdef AFFINE_WRITER
    constexpr uint32_t first_job = 2;
    const auto output = TensorAccessor(args, tensor, out_bytes);
#else
    constexpr uint32_t first_job = 2 + constants;
    const auto input = TensorAccessor(args, tensor, fp32_bytes);
#endif
    for (uint32_t job = 0; job < jobs; ++job) {
        const uint32_t at = first_job + 3 * job;
        const uint32_t col = get_arg_val<uint32_t>(at);
        const uint32_t begin = get_arg_val<uint32_t>(at + 1);
        const uint32_t rows = get_arg_val<uint32_t>(at + 2);
#ifndef AFFINE_WRITER
        cb_reserve_back(1, constants);
        const uint32_t factors = get_write_ptr(1);
        for (uint32_t i = 0; i < constants; ++i) {
            const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + i), fp32_bytes);
            noc_async_read_page(col, src, factors + i * fp32_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(1, constants);
#endif
        for (uint32_t row = 0; row < rows; row += block) {
            const uint32_t n = rows - row < block ? rows - row : block;
#ifdef AFFINE_WRITER
            cb_wait_front(16, block);
            const uint32_t base = get_read_ptr(16);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_page((begin + row + i) * cols + col, output, base + i * out_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(16, block);
#else
            cb_reserve_back(0, block);
            const uint32_t base = get_write_ptr(0);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read_page((begin + row + i) * cols + col, input, base + i * fp32_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(0, block);
#endif
        }
    }
}
