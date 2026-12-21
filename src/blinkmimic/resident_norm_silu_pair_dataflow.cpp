#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t width = 16, tile_bytes = 2048;
#ifdef PACK_BFP8_OUTPUT
constexpr uint32_t output_tile_bytes = 1088;
#else
constexpr uint32_t output_tile_bytes = tile_bytes;
#endif
constexpr uint32_t owned = 15, exchange = 14;
constexpr auto args = TensorAccessorArgs<0>();
constexpr auto out_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();

template <typename Layout = decltype(args)>
void read_tiles(uint32_t cb, uint32_t address, uint32_t first, uint32_t count, Layout layout = args) {
    cb_reserve_back(cb, count);
    const auto accessor = TensorAccessor(layout, address, tile_bytes);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_read_page(first + i, accessor, base + i * tile_bytes);
    }
}

void read_affine(uint32_t cb, uint32_t address, uint32_t first) {
#ifdef SHORT_AFFINE_READS
    // The row-broadcast input uses the first row in each of the two horizontal
    // faces. There are 16 BF16 values in each face row.
    constexpr uint32_t face_bytes = 512, row_bytes = 32;
    cb_reserve_back(cb, width);
    const auto accessor = TensorAccessor(args, address, tile_bytes);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t dst = base + i * tile_bytes;
        noc_async_read(accessor.get_noc_addr(first + i, 0), dst, row_bytes);
        noc_async_read(accessor.get_noc_addr(first + i, face_bytes), dst + face_bytes, row_bytes);
    }
#else
    read_tiles(cb, address, first, width);
#endif
}
}

void kernel_main() {
    const uint32_t work = get_arg_val<uint32_t>(0);
    const uint32_t row = work / 2, col = (work % 2) * width;
    const uint32_t first = row * 2 * width + col;
#ifdef NORM_WRITER
    const uint32_t sem = get_semaphore(0);
    auto* volatile signal = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
#ifdef NORM_REVERSE
    constexpr uint32_t peer_at = 2;
#else
    constexpr uint32_t peer_at = 5;
#endif
    const uint32_t x = get_arg_val<uint32_t>(peer_at), y = get_arg_val<uint32_t>(peer_at + 1);

    cb_reserve_back(exchange, 2);
    cb_wait_front(owned, 2);
    const uint32_t inbox = get_write_ptr(exchange);
    const uint32_t source = get_read_ptr(owned);
    noc_async_write(source, get_noc_addr(x, y, inbox), 4096);
    noc_async_write(source + 4096, get_noc_addr(x, y, inbox + 4096), 4096);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    noc_semaphore_wait(signal, 1);
    noc_semaphore_set(signal, 0);
    cb_push_back(exchange, 2);

    const auto output = TensorAccessor(out_args, get_arg_val<uint32_t>(1), output_tile_bytes);
    cb_wait_front(9, width);
    const uint32_t base = get_read_ptr(9);
    for (uint32_t i = 0; i < width; ++i) {
        noc_async_write_page(first + i, output, base + i * output_tile_bytes);
    }
#ifndef NORM_REVERSE
    const auto saved = TensorAccessor(args, get_arg_val<uint32_t>(2), tile_bytes);
    cb_wait_front(17, width);
    const uint32_t normalized = get_read_ptr(17);
    for (uint32_t i = 0; i < width; ++i) {
        noc_async_write_page(first + i, saved, normalized + i * tile_bytes);
    }
    if (col == 0) {
        const auto mean = TensorAccessor(args, get_arg_val<uint32_t>(3), tile_bytes);
        const auto rstd = TensorAccessor(args, get_arg_val<uint32_t>(4), tile_bytes);
        cb_wait_front(7, 1);
        cb_wait_front(4, 1);
        noc_async_write_page(row, mean, get_read_ptr(7));
        noc_async_write_page(row, rstd, get_read_ptr(4));
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(9, width);
#ifndef NORM_REVERSE
    cb_pop_front(17, width);
    cb_pop_front(7, 1);
    cb_pop_front(4, 1);
#endif
#else
    read_tiles(0, get_arg_val<uint32_t>(1), 0, 1);
#ifdef NORM_REVERSE
    constexpr auto incoming_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
#ifndef PIPELINE_NORM_INPUT
    read_tiles(17, get_arg_val<uint32_t>(2), first, width);
    read_tiles(18, get_arg_val<uint32_t>(3), first, width, incoming_args);
#endif
    read_affine(2, get_arg_val<uint32_t>(4), col);
    read_tiles(4, get_arg_val<uint32_t>(5), row, 1);
    read_tiles(7, get_arg_val<uint32_t>(6), row, 1);
    read_tiles(6, get_arg_val<uint32_t>(7), first, width);
    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(2, width);
    cb_push_back(4, 1);
    cb_push_back(7, 1);
    cb_push_back(6, width);
#ifdef PIPELINE_NORM_INPUT
    constexpr uint32_t chunk = 4;
    for (uint32_t start = 0; start < width; start += chunk) {
        read_tiles(17, get_arg_val<uint32_t>(2), first + start, chunk);
        read_tiles(18, get_arg_val<uint32_t>(3), first + start, chunk, incoming_args);
        noc_async_read_barrier();
        cb_push_back(17, chunk);
        cb_push_back(18, chunk);
    }
#else
    cb_push_back(17, width);
    cb_push_back(18, width);
#endif
#else
    read_affine(2, get_arg_val<uint32_t>(2), col);
    read_affine(3, get_arg_val<uint32_t>(3), col);
    read_tiles(6, get_arg_val<uint32_t>(4), first, width);
    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(2, width);
    cb_push_back(3, width);
    cb_push_back(6, width);
#endif
#endif
}
