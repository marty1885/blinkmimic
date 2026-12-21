#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t page_bytes = get_compile_time_arg_val(0);
constexpr uint32_t col_tiles = get_compile_time_arg_val(1);
constexpr uint32_t source_tiles = get_compile_time_arg_val(2);
constexpr uint32_t output_tiles = get_compile_time_arg_val(3);
constexpr uint32_t source_row = get_compile_time_arg_val(4);
constexpr uint32_t target_row = get_compile_time_arg_val(5);
constexpr uint32_t rows = get_compile_time_arg_val(6);
constexpr uint32_t face_bytes = page_bytes / 4;
constexpr uint32_t row_bytes = face_bytes / 16;

uint32_t min_of(uint32_t a, uint32_t b) { return a < b ? a : b; }

#ifndef ROW_SLICE_WRITER
void fill_zero(uint32_t begin, uint32_t bytes) {
    while (bytes) {
        const uint32_t chunk = min_of(bytes, MEM_ZEROS_SIZE);
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), begin, chunk);
        begin += chunk;
        bytes -= chunk;
    }
}

template <class Accessor>
void read_page(const Accessor& input, uint32_t index, uint32_t target) {
    const uint32_t column = index % col_tiles;
    const uint32_t first_row = (index / col_tiles % output_tiles) * 32;
    const uint32_t group = index / (col_tiles * output_tiles);
    const uint32_t source_group = group * source_tiles;
    if (first_row >= target_row && first_row + 32 <= target_row + rows) {
        const uint32_t start = source_row + first_row - target_row;
        if (start % 32 == 0) {
            noc_async_read_page((source_group + start / 32) * col_tiles + column, input, target);
            return;
        }
    }
    for (uint32_t face = 0; face < 4; ++face) {
        const uint32_t row = first_row + (face / 2) * 16;
        const uint32_t live_start = row < target_row ? min_of(row + 16, target_row) : row;
        const uint32_t live_end = min_of(row + 16, target_row + rows);
        const uint32_t address = target + face * face_bytes;
        if (live_end <= live_start) {
            fill_zero(address, face_bytes);
            continue;
        }
        fill_zero(address, (live_start - row) * row_bytes);
        for (uint32_t dst = live_start; dst < live_end;) {
            const uint32_t src = source_row + dst - target_row;
            const uint32_t count = min_of(live_end - dst, 16 - src % 16);
            const uint32_t tile = (source_group + src / 32) * col_tiles + column;
            const uint32_t src_face = src / 16 % 2 * 2 + face % 2;
            const uint32_t src_offset = src_face * face_bytes + src % 16 * row_bytes;
            noc_async_read(input.get_noc_addr(tile, src_offset), address + (dst - row) * row_bytes,
                           count * row_bytes);
            dst += count;
        }
        fill_zero(address + (live_end - row) * row_bytes, (row + 16 - live_end) * row_bytes);
    }
}
#endif
}

void kernel_main() {
    constexpr uint32_t block_size = 8, buffer = 0;
    constexpr auto layout = TensorAccessorArgs<7>();
    const auto tensor = TensorAccessor(layout, get_arg_val<uint32_t>(2), page_bytes);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t end = first + get_arg_val<uint32_t>(1);
    for (uint32_t block = first; block < end; block += block_size) {
        const uint32_t count = min_of(block_size, end - block);
#ifdef ROW_SLICE_WRITER
        cb_wait_front(buffer, block_size);
        const uint32_t scratch = get_read_ptr(buffer);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_write_page(block + i, tensor, scratch + page_bytes * i);
        }
        noc_async_write_barrier();
        cb_pop_front(buffer, block_size);
#else
        cb_reserve_back(buffer, block_size);
        const uint32_t scratch = get_write_ptr(buffer);
        for (uint32_t i = 0; i < count; ++i) {
            read_page(tensor, block + i, scratch + page_bytes * i);
        }
        noc_async_read_barrier();
        cb_push_back(buffer, block_size);
#endif
    }
}
