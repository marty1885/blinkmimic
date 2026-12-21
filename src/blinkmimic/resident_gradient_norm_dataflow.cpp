#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bytes = 4096;
    constexpr uint32_t block = 8;
    constexpr bool mixed = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
#ifdef NORM_WRITER
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(0), bytes);
    const uint32_t tile = get_arg_val<uint32_t>(1);
    cb_wait_front(16, 1);
    noc_async_write_page(tile, output, get_read_ptr(16));
    noc_async_write_barrier();
    cb_pop_front(16, 1);
#else
    const uint32_t segments = get_arg_val<uint32_t>(0);
    for (uint32_t i = 0; i < segments; ++i) {
        const uint32_t at = 1 + 4 * i;
        const bool narrow = mixed && get_arg_val<uint32_t>(at + 3);
        const uint32_t tile_bytes = narrow ? 2048 : bytes;
        const uint32_t buffer = narrow ? 2 : 0;
        const auto input = TensorAccessor(args, get_arg_val<uint32_t>(at), tile_bytes);
        const uint32_t begin = get_arg_val<uint32_t>(at + 1);
        const uint32_t tiles = get_arg_val<uint32_t>(at + 2);
        for (uint32_t first = 0; first < tiles; first += block) {
            const uint32_t count = tiles - first < block ? tiles - first : block;
            cb_reserve_back(buffer, block);
            const uint32_t target = get_write_ptr(buffer);
            for (uint32_t k = 0; k < count; ++k) {
                noc_async_read_page(begin + first + k, input, target + k * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(buffer, block);
        }
    }
#endif
}
