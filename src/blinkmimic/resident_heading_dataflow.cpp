#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tensors = get_compile_time_arg_val(0);
#ifdef HEADING_WRITER
    constexpr uint32_t l1_outputs = get_compile_time_arg_val(1);
    constexpr uint32_t args_start = 2;
#else
    constexpr uint32_t args_start = 1;
#endif
#ifdef BROADCAST_BODY_PAGES
    constexpr uint32_t body_pages = get_compile_time_arg_val(args_start);
    constexpr uint32_t broadcast = get_compile_time_arg_val(args_start + 1);
    constexpr auto layout = TensorAccessorArgs<args_start + 2>();
#elif defined(COMPACT_SCALAR_FACES)
    constexpr uint32_t compact_first = get_compile_time_arg_val(args_start);
    constexpr uint32_t compact_end = get_compile_time_arg_val(args_start + 1);
    constexpr auto layout = TensorAccessorArgs<args_start + 2>();
#else
    constexpr auto layout = TensorAccessorArgs<args_start>();
#endif
#if defined(HEADING_WRITER) && !defined(SCALAR_FACE_SHARDS) && !defined(ROW_HALF_SHARDS)
    constexpr auto l1_layout = TensorAccessorArgs<layout.next_compile_time_args_offset()>();
#endif
#ifdef BF16_TILES
    constexpr uint32_t bytes = 2048;
#else
    constexpr uint32_t bytes = 4096;
#endif
#if defined(SCALAR_FACE_SHARDS) || defined(ROW_HALF_SHARDS)
    constexpr uint32_t face_bytes = bytes / 4;
#endif
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t end = begin + get_arg_val<uint32_t>(1);
    for (uint32_t work = begin; work < end; ++work) {
#if defined(SCALAR_FACE_SHARDS) || defined(ROW_HALF_SHARDS)
        const uint32_t tile = work / 2;
        const uint32_t offset = (work % 2) * 2 * face_bytes;
#else
        const uint32_t tile = work;
#endif
#ifdef HEADING_WRITER
        cb_wait_front(16, tensors);
        const uint32_t ptr = get_read_ptr(16);
        for (uint32_t index = 0; index < tensors; ++index) {
            const uint32_t address = get_arg_val<uint32_t>(2 + index);
#if defined(ROW_HALF_SHARDS)
            static_assert(l1_outputs == 0);
            const auto output = TensorAccessor(layout, address, bytes);
            noc_async_write(ptr + bytes * index, output.get_noc_addr(tile, offset), 2 * face_bytes);
#elif defined(SCALAR_FACE_SHARDS)
            static_assert(l1_outputs == 0);
            const auto output = TensorAccessor(layout, address, bytes);
#ifdef COMPACT_SCALAR_FACES
            if (index >= compact_first && index < compact_end) {
                noc_async_write(ptr + bytes * index, output.get_noc_addr(work / 4, (work % 4) * face_bytes), face_bytes);
                continue;
            }
#endif
            noc_async_write(ptr + bytes * index, output.get_noc_addr(tile, offset), face_bytes);
            // Clear the right face using transfers bounded by the reserved zero page.
            static_assert(face_bytes % MEM_ZEROS_SIZE == 0);
            for (uint32_t cleared = 0; cleared < face_bytes; cleared += MEM_ZEROS_SIZE) {
                noc_async_write(
                    MEM_ZEROS_BASE, output.get_noc_addr(tile, offset + face_bytes + cleared), MEM_ZEROS_SIZE);
            }
#else
            if (index < l1_outputs) {
                const auto output = TensorAccessor(l1_layout, address, bytes);
                noc_async_write_page(tile, output, ptr + bytes * index);
            } else {
                const auto output = TensorAccessor(layout, address, bytes);
                noc_async_write_page(tile, output, ptr + bytes * index);
            }
#endif
        }
        noc_async_write_barrier();
        cb_pop_front(16, tensors);
#else
        cb_reserve_back(0, tensors);
        const uint32_t ptr = get_write_ptr(0);
        for (uint32_t index = 0; index < tensors; ++index) {
            const auto input = TensorAccessor(layout, get_arg_val<uint32_t>(2 + index), bytes);
#if defined(ROW_HALF_SHARDS)
            noc_async_read(input.get_noc_addr(tile, offset), ptr + bytes * index, 2 * face_bytes);
#elif defined(SCALAR_FACE_SHARDS)
#ifdef COMPACT_SCALAR_FACES
            if (index >= compact_first && index < compact_end) {
                noc_async_read(input.get_noc_addr(work / 4, (work % 4) * face_bytes), ptr + bytes * index, face_bytes);
                continue;
            }
#endif
            noc_async_read(input.get_noc_addr(tile, offset), ptr + bytes * index, face_bytes);
#else
#ifdef BROADCAST_BODY_PAGES
            const uint32_t page = (broadcast & (1u << index)) ? tile % body_pages : tile;
#else
            const uint32_t page = tile;
#endif
            noc_async_read_page(page, input, ptr + bytes * index);
#endif
        }
        noc_async_read_barrier();
        cb_push_back(0, tensors);
#endif
    }
}
