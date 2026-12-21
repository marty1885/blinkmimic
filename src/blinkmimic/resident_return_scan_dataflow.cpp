#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t mode = get_compile_time_arg_val(0);
constexpr uint32_t horizon = get_compile_time_arg_val(1);
constexpr uint32_t pages_per_step = get_compile_time_arg_val(2);
constexpr auto layout = TensorAccessorArgs<3>();
constexpr uint32_t tile_bytes = 4096;
constexpr uint32_t face_bytes = tile_bytes / 4;
constexpr uint32_t input_tiles = mode == 0 ? 1 + 2 * horizon : mode == 1 ? 2 + 2 * horizon : 1 + 3 * horizon;

void read_face(uint32_t address, uint32_t page, uint32_t face_offset, uint32_t target) {
    const auto tensor = TensorAccessor(layout, address, tile_bytes);
    noc_async_read(tensor.get_noc_addr(page, face_offset), target, face_bytes);
}

void write_face(uint32_t address, uint32_t page, uint32_t face_offset, uint32_t source) {
    const auto tensor = TensorAccessor(layout, address, tile_bytes);
    noc_async_write(source, tensor.get_noc_addr(page, face_offset), face_bytes);
    static_assert(face_bytes % MEM_ZEROS_SIZE == 0);
    for (uint32_t offset = 0; offset < face_bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_write(
            MEM_ZEROS_BASE, tensor.get_noc_addr(page, face_offset + face_bytes + offset), MEM_ZEROS_SIZE);
    }
}
}

void kernel_main() {
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t page = work / 2;
        const uint32_t face_offset = (work % 2) * 2 * face_bytes;
#ifdef RETURN_SCAN_WRITER
        constexpr uint32_t output = 16;
        if constexpr (mode != 2) {
            cb_wait_front(output, 1);
            const uint32_t address = get_arg_val<uint32_t>(mode == 1 ? 4 : 2);
            write_face(address, page, face_offset, get_read_ptr(output));
            noc_async_write_barrier();
            cb_pop_front(output, 1);
        }
        if constexpr (mode != 0) {
            constexpr uint32_t survival_output = 17;
            for (uint32_t t = horizon; t-- > 0;) {
                cb_wait_front(output, 1);
                const uint32_t p = page + t * pages_per_step;
                write_face(get_arg_val<uint32_t>(2), p, face_offset, get_read_ptr(output));
                if constexpr (mode == 1) {
                    cb_wait_front(survival_output, 1);
                    write_face(get_arg_val<uint32_t>(3), p, face_offset, get_read_ptr(survival_output));
                }
                noc_async_write_barrier();
                cb_pop_front(output, 1);
                if constexpr (mode == 1) {
                    cb_pop_front(survival_output, 1);
                }
            }
        }
#else
        constexpr uint32_t input = 0;
        const uint32_t reward_address = get_arg_val<uint32_t>(2);
        const uint32_t survival_address = get_arg_val<uint32_t>(3);
        const uint32_t value_address = get_arg_val<uint32_t>(4);
        cb_reserve_back(input, input_tiles);
        const uint32_t source = get_write_ptr(input);
        read_face(value_address, page + (mode == 2 ? horizon * pages_per_step : 0), face_offset, source);
        if constexpr (mode == 1) {
            read_face(get_arg_val<uint32_t>(5), page, face_offset, source + tile_bytes);
        }
        for (uint32_t t = 0; t < horizon; ++t) {
            constexpr uint32_t offset = mode == 1 ? 2 : 1;
            constexpr uint32_t stride = mode == 2 ? 3 : 2;
            const uint32_t p = page + t * pages_per_step;
            const uint32_t target = source + (offset + stride * t) * tile_bytes;
            read_face(reward_address, p, face_offset, target);
            read_face(survival_address, p, face_offset, target + tile_bytes);
            if constexpr (mode == 2) {
                read_face(value_address, p + pages_per_step, face_offset, target + 2 * tile_bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(input, input_tiles);
#endif
    }
}
