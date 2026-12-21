#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t width = get_compile_time_arg_val(0);
    constexpr uint32_t first_tile = get_compile_time_arg_val(1);
    constexpr uint32_t channel_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t channels = get_compile_time_arg_val(3);
    constexpr uint32_t blocks = get_compile_time_arg_val(4);
    constexpr auto args = TensorAccessorArgs<5>();
    constexpr uint32_t tile_bytes = 4096, face_bytes = 1024, row_bytes = 64, burst = 8;
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto tensor = TensorAccessor(args, get_arg_val<uint32_t>(2), tile_bytes);
#ifdef REFERENCE_BODY_WRITER
    const uint32_t scratch = get_write_ptr(24);
#endif
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t block = work / channel_tiles, channel_tile = work % channel_tiles;
#ifdef REFERENCE_BODY_WRITER
        const uint32_t first_channel = channel_tile * 32;
        const uint32_t valid = channels - first_channel < 32 ? channels - first_channel : 32;
#endif
        for (uint32_t row = 0; row < 32; row += burst) {
#ifdef REFERENCE_BODY_WRITER
            cb_wait_front(16, burst);
            const uint32_t source = get_read_ptr(16);
            for (uint32_t i = 0; i < burst; ++i) {
                const uint32_t env = row + i;
                const uint32_t dest_row = (env / 16) * 2 * face_bytes + (env % 16) * row_bytes;
                for (uint32_t ch = 0; ch < valid; ++ch) {
                    const uint32_t source_row = (ch / 16) * 2 * face_bytes + (ch % 16) * row_bytes;
                    const uint32_t from = source + i * tile_bytes + source_row;
                    // Assemble the destination tile in L1 before a full-page DRAM write.
                    const uint64_t to = get_noc_addr(scratch + ch * tile_bytes + dest_row);
                    noc_async_write(from, to, row_bytes);
                    noc_async_write(from + face_bytes, to + face_bytes, row_bytes);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(16, burst);
#else
            cb_reserve_back(0, burst);
            const uint32_t dest = get_write_ptr(0);
            for (uint32_t i = 0; i < burst; ++i) {
                const uint32_t page = (block * 32 + row + i) * width + first_tile + channel_tile;
                noc_async_read_page(page, tensor, dest + i * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(0, burst);
#endif
        }
#ifdef REFERENCE_BODY_WRITER
        for (uint32_t ch = 0; ch < valid; ++ch) {
            noc_async_write_page((first_channel + ch) * blocks + block, tensor, scratch + ch * tile_bytes);
        }
        noc_async_write_barrier();
#endif
    }
}
