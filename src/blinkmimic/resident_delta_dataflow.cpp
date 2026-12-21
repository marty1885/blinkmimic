#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tensors = get_compile_time_arg_val(0);
#ifdef HEADING_WRITER
    constexpr uint32_t mode = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
#else
    constexpr uint32_t mode = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
#endif
    constexpr uint32_t tile_bytes = 4096;
    constexpr uint32_t half_bytes = 2048;
    constexpr uint32_t packed_tiles = 3;
    constexpr uint32_t bf16_tile = 2048, bf16_half = bf16_tile / 2;
    constexpr bool mixed = (mode & 8) != 0, reverse = (mode & 1) != 0;
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

#ifndef HEADING_WRITER
    if constexpr (mode & 4) {
        constexpr uint32_t factors = reverse ? 1 : 2;
        constexpr uint32_t pages = factors * packed_tiles;
        cb_reserve_back(1, pages);
        const uint32_t base = get_write_ptr(1);
        for (uint32_t field = 0; field < factors; ++field) {
            const auto source = TensorAccessor(args, get_arg_val<uint32_t>(2 + tensors - factors + field), tile_bytes);
            for (uint32_t tile = 0; tile < packed_tiles; ++tile) {
                // Each worker operates on a half tile. The row broadcast
                // reads only the first row of its two source faces.
                const uint32_t local = base + (field * packed_tiles + tile) * tile_bytes;
                constexpr uint32_t row = 16 * sizeof(float), face = 16 * row;
                noc_async_read(source.get_noc_addr(tile, 0), local, row);
                noc_async_read(source.get_noc_addr(tile, face), local + face, row);
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, pages);
    }
    constexpr uint32_t values = tensors - ((mode & 4) ? ((mode & 1) ? 1 : 2) : 0);
#endif

    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t row = work / 2;
        const uint32_t offset = (work % 2) * half_bytes;
#ifdef HEADING_WRITER
        constexpr uint32_t pages = tensors <= 2 ? tensors + packed_tiles - 1 : tensors;
        constexpr uint32_t mixed_pages = mixed && reverse ? packed_tiles : 0;
        if constexpr (mixed_pages != 0) {
            cb_wait_front(17, mixed_pages);
            const uint32_t base = get_read_ptr(17);
            const auto destination = TensorAccessor(args, get_arg_val<uint32_t>(2), bf16_tile);
            for (uint32_t i = 0; i < mixed_pages; ++i) {
                noc_async_write(base + i * bf16_tile,
                                destination.get_noc_addr(row * packed_tiles + i, (work % 2) * bf16_half), bf16_half);
            }
        }
        if constexpr (pages > mixed_pages) {
            cb_wait_front(16, pages - mixed_pages);
        }
        const uint32_t base = pages > mixed_pages ? get_read_ptr(16) : 0;
        for (uint32_t i = mixed_pages; i < pages; ++i) {
            const bool packed = tensors <= 2 && i < packed_tiles;
            const uint32_t index = tensors <= 2 ? (packed ? 0 : i - packed_tiles + 1) : i;
            const auto destination = TensorAccessor(args, get_arg_val<uint32_t>(2 + index), tile_bytes);
            const uint32_t page = packed ? row * packed_tiles + i : row;
            noc_async_write(base + (i - mixed_pages) * tile_bytes, destination.get_noc_addr(page, offset), half_bytes);
        }
        noc_async_write_barrier();
        if constexpr (pages > mixed_pages) {
            cb_pop_front(16, pages - mixed_pages);
        }
        if constexpr (mixed_pages != 0) {
            cb_pop_front(17, mixed_pages);
        }
#else
        constexpr uint32_t pages = values <= 3 ? values + packed_tiles - 1 : values;
        constexpr uint32_t mixed_pages = mixed && !reverse ? packed_tiles : 0;
        if constexpr (mixed_pages != 0) {
            cb_reserve_back(2, mixed_pages);
            const uint32_t base = get_write_ptr(2);
            const auto source = TensorAccessor(args, get_arg_val<uint32_t>(2), bf16_tile);
            for (uint32_t i = 0; i < mixed_pages; ++i) {
                noc_async_read(source.get_noc_addr(row * packed_tiles + i, (work % 2) * bf16_half),
                               base + i * bf16_tile, bf16_half);
            }
        }
        if constexpr (pages > mixed_pages) {
            cb_reserve_back(0, pages - mixed_pages);
        }
        const uint32_t base = pages > mixed_pages ? get_write_ptr(0) : 0;
        for (uint32_t i = mixed_pages; i < pages; ++i) {
            const bool packed = values <= 3 && i < packed_tiles;
            const uint32_t index = values <= 3 ? (packed ? 0 : i - packed_tiles + 1) : i;
            const auto source = TensorAccessor(args, get_arg_val<uint32_t>(2 + index), tile_bytes);
            const uint32_t page = packed ? row * packed_tiles + i : row;
            noc_async_read(source.get_noc_addr(page, offset), base + (i - mixed_pages) * tile_bytes, half_bytes);
        }
        noc_async_read_barrier();
        if constexpr (pages > mixed_pages) {
            cb_push_back(0, pages - mixed_pages);
        }
        if constexpr (mixed_pages != 0) {
            cb_push_back(2, mixed_pages);
        }
#endif
    }
}
