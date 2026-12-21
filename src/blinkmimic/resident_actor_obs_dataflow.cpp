#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t bytes = 4096;
constexpr uint32_t half = bytes / 2;
constexpr uint32_t cells = 4;
constexpr uint32_t first_field[] = {0, 2, 6, 7};
constexpr uint32_t field_count[] = {2, 4, 1, 1};
}

void kernel_main() {
#ifdef HEADING_WRITER
    constexpr bool reverse = get_compile_time_arg_val(2);
    constexpr bool mixed = get_compile_time_arg_val(4);
    constexpr auto layout = TensorAccessorArgs<5>();
#else
    constexpr bool reverse = get_compile_time_arg_val(1);
    constexpr uint32_t mask = get_compile_time_arg_val(2);
    constexpr bool mixed = get_compile_time_arg_val(3);
    constexpr auto layout = TensorAccessorArgs<4>();
#endif
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t cell = work % cells;
        const uint32_t row = work / (2 * cells);
        const uint32_t offset = (work / cells % 2) * half;
#ifdef HEADING_WRITER
        const uint32_t pages = reverse ? field_count[cell] : 1;
        constexpr uint32_t output = !reverse && mixed ? 18 : 16;
        cb_wait_front(output, pages);
        const uint32_t ptr = get_read_ptr(output);
        if constexpr (reverse) {
            for (uint32_t i = 0; i < pages; ++i) {
                const auto dst = TensorAccessor(layout, get_arg_val<uint32_t>(2 + first_field[cell] + i), bytes);
                noc_async_write(ptr + bytes * i, dst.get_noc_addr(row, offset), half);
            }
        } else {
            constexpr uint32_t tile_bytes = mixed ? 2048 : bytes;
            const auto dst = TensorAccessor(layout, get_arg_val<uint32_t>(2), tile_bytes);
            noc_async_write(ptr, dst.get_noc_addr(row * cells + cell, mixed ? offset / 2 : offset), tile_bytes / 2);
        }
        noc_async_write_barrier();
        cb_pop_front(output, pages);
#else
        cb_reserve_back(0, 8);
        const uint32_t ptr = get_write_ptr(0);
        const auto read = [&](uint32_t tensor, uint32_t page, uint32_t slot, uint32_t inner_offset = 0) {
            const auto source = TensorAccessor(layout, get_arg_val<uint32_t>(2 + tensor), bytes);
            noc_async_read(source.get_noc_addr(page, inner_offset), ptr + bytes * slot, half);
        };
        if constexpr (reverse) {
            const uint32_t left = cell == 3 ? 2 : cell;
            const bool two = cell == 0 || cell == 3;
            if constexpr (mixed) {
                cb_reserve_back(2, 2);
                const auto source = TensorAccessor(layout, get_arg_val<uint32_t>(2), 2048);
                const uint32_t gradient = get_write_ptr(2);
                noc_async_read(source.get_noc_addr(row * cells + left, offset / 2), gradient, 1024);
                if (two) {
                    noc_async_read(source.get_noc_addr(row * cells + left + 1, offset / 2), gradient + 2048, 1024);
                }
            } else {
                read(0, row * cells + left, 0, offset);
                if (two) {
                    read(0, row * cells + left + 1, 1, offset);
                }
            }
            read(1, left, 2);
            if (two) {
                read(1, left + 1, 3);
            }
            for (uint32_t i = 0; i < field_count[cell]; ++i) {
                if (mask & (1u << (first_field[cell] + i))) {
                    read(2 + first_field[cell] + i, row, 4 + i, offset);
                }
            }
        } else {
            // Sources are q, qd, body angular velocity, three gravity
            // components, previous action, relative rotation, offsets,
            // default q, observation scale, and per-step affine bias.
            switch (cell) {
                case 0:
                    read(0, row, 0, offset);
                    read(1, row, 1, offset);
                    read(8, row, 2, offset);
                    read(9, 0, 3);
                    break;
                case 1:
                    for (uint32_t i = 0; i < 5; ++i) {
                        read(1 + i, row, i, offset);
                    }
                    break;
                case 2:
                    read(6, row, 0, offset);
                    read(7, row, 1, offset);
                    break;
                default:
                    read(7, row, 0, offset);
                    break;
            }
            read(10, cell, 6);
            read(11, row * cells + cell, 7, offset);
        }
        noc_async_read_barrier();
        cb_push_back(0, 8);
        if constexpr (reverse && mixed) {
            cb_push_back(2, 2);
        }
#endif
    }
}
