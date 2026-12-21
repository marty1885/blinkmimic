#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t bodies = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = get_compile_time_arg_val(1);
    constexpr uint32_t width = (3 * bodies + 31) / 32;
    constexpr auto args = TensorAccessorArgs<2>();
    constexpr uint32_t tile_bytes = 4096, face_bytes = 1024, row_bytes = 64, burst = 8;
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
#ifdef CRITIC_BODY_WRITER
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(2), tile_bytes);
#else
    const uint32_t scratch = get_write_ptr(24);
#endif
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t block = work / width, tile = work % width;
#ifndef CRITIC_BODY_WRITER
        const uint32_t first = tile * 32;
        const uint32_t valid = 3 * bodies - first < 32 ? 3 * bodies - first : 32;
        for (uint32_t col = 0; col < valid; ++col) {
            const uint32_t channel = first + col;
            const auto input = TensorAccessor(args, get_arg_val<uint32_t>(2 + channel % 3), tile_bytes);
            noc_async_read_page(channel / 3 * blocks + block, input, scratch + col * tile_bytes);
        }
        noc_async_read_barrier();
#endif
        for (uint32_t row = 0; row < 32; row += burst) {
#ifdef CRITIC_BODY_WRITER
            cb_wait_front(16, burst);
            const uint32_t src = get_read_ptr(16);
            for (uint32_t i = 0; i < burst; ++i) {
                noc_async_write_page((block * 32 + row + i) * width + tile, output, src + i * tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(16, burst);
#else
            cb_reserve_back(0, burst);
            const uint32_t dest = get_write_ptr(0);
            for (uint32_t i = 0; i < burst; ++i) {
                const uint32_t env = row + i;
                const uint32_t src_row = (env / 16) * 2 * face_bytes + (env % 16) * row_bytes;
                for (uint32_t col = 0; col < 32; ++col) {
                    const uint32_t dest_row = (col / 16) * 2 * face_bytes + (col % 16) * row_bytes;
                    const uint32_t src = scratch + col * tile_bytes + src_row;
                    const uint32_t target = dest + i * tile_bytes + dest_row;
                    const bool live = col < valid;
                    noc_async_write(live ? src : MEM_ZEROS_BASE, get_noc_addr(target), row_bytes);
                    noc_async_write(live ? src + face_bytes : MEM_ZEROS_BASE,
                                    get_noc_addr(target + face_bytes), row_bytes);
                }
            }
            noc_async_write_barrier();
            cb_push_back(0, burst);
#endif
        }
    }
}
