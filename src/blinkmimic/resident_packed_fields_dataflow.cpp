#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t tile_bytes = 4096;
constexpr uint32_t face_bytes = 1024;
constexpr uint32_t face_row_bytes = 64;

uint32_t face_row_offset(uint32_t row, uint32_t column_face) {
    return (row / 16 * 2 + column_face) * face_bytes + row % 16 * face_row_bytes;
}
}  // namespace

void kernel_main() {
#ifdef HEADING_WRITER
    constexpr uint32_t args = 2;
#else
    constexpr uint32_t args = 1;
#endif
    constexpr uint32_t groups = get_compile_time_arg_val(args);
    constexpr uint32_t row_tiles = get_compile_time_arg_val(args + 1);
    constexpr uint32_t fields = get_compile_time_arg_val(args + 2);
    constexpr bool unpack = get_compile_time_arg_val(args + 3) != 0;
    constexpr uint32_t plane_tiles = row_tiles / 32;
    constexpr auto access_args = TensorAccessorArgs<args + 4>();
    const auto tensor = TensorAccessor(access_args, get_arg_val<uint32_t>(2), tile_bytes);
    const uint32_t begin = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    for (uint32_t job = begin; job < begin + count; ++job) {
        const uint32_t group = job / row_tiles;
        const uint32_t row_tile = job % row_tiles;
        // One expanded tile becomes one row in each field plane. Adjacent
        // workers own distinct packed rows and write two aligned face strips.
        const uint32_t packed_page = group * plane_tiles + row_tile / 32;
        const uint32_t packed_row = row_tile % 32;
#ifdef HEADING_WRITER
        cb_wait_front(16, 1);
        const uint32_t buffer = get_read_ptr(16);
        if constexpr (unpack) {
            noc_async_write_page(job, tensor, buffer);
        } else {
            for (uint32_t field = 0; field < fields; ++field) {
                const uint32_t page = field * groups * plane_tiles + packed_page;
                for (uint32_t side = 0; side < 2; ++side) {
                    noc_async_write(buffer + face_row_offset(field, side),
                                    tensor.get_noc_addr(page, face_row_offset(packed_row, side)),
                                    face_row_bytes);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
#else
        cb_reserve_back(0, 1);
        const uint32_t buffer = get_write_ptr(0);
        if constexpr (unpack) {
            for (uint32_t field = 0; field < 32; ++field) {
                const uint32_t page = field * groups * plane_tiles + packed_page;
                for (uint32_t side = 0; side < 2; ++side) {
                    const uint64_t source = field < fields
                        ? tensor.get_noc_addr(page, face_row_offset(packed_row, side))
                        : get_noc_addr(MEM_ZEROS_BASE);
                    noc_async_read(source, buffer + face_row_offset(field, side), face_row_bytes);
                }
            }
        } else {
            noc_async_read_page(job, tensor, buffer);
        }
        noc_async_read_barrier();
        cb_push_back(0, 1);
#endif
    }
}
