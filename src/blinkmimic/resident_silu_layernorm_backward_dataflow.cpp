#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

namespace {
constexpr uint32_t width = 32;
constexpr uint32_t bf16_bytes = 2048;
constexpr uint32_t fp32_bytes = 4096;
}

void kernel_main() {
    const uint32_t row = get_arg_val<uint32_t>(0);
#ifdef WRITE_GRADIENTS
    constexpr uint32_t partial_rows = get_compile_time_arg_val(0);
    constexpr auto dx_args = TensorAccessorArgs<1>();
    constexpr auto partial_args = TensorAccessorArgs<dx_args.next_compile_time_args_offset()>();
    const auto dx = TensorAccessor(dx_args, get_arg_val<uint32_t>(1));
    const auto partial = TensorAccessor(partial_args, get_arg_val<uint32_t>(2));
    constexpr uint32_t face_row_bytes = 64;
    const uint32_t face = row % 32 / 16 * 2;
    const uint32_t face_row = row % 16 * face_row_bytes;
    const uint32_t partial_row = row / 32;
    for (uint32_t col = 0; col < width; col += 3) {
        const uint32_t count = std::min<uint32_t>(3, width - col);
        cb_wait_front(19, 3);
        cb_wait_front(20, 3);
        const uint32_t dgamma = get_read_ptr(19);
        const uint32_t dbeta = get_read_ptr(20);
        write_tiles_by_row<false>(9, dx, row * width + col, count, bf16_bytes, 3);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t page = partial_row * width + col + i;
            const uint32_t beta_page = page + partial_rows / 32 * width;
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t src_offset = i * fp32_bytes + side * 1024;
                const uint32_t dst_offset = (face + side) * 1024 + face_row;
                noc_async_write(dgamma + src_offset, partial.get_noc_addr(page, dst_offset), face_row_bytes);
                noc_async_write(dbeta + src_offset, partial.get_noc_addr(beta_page, dst_offset), face_row_bytes);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(9, 3);
        cb_pop_front(19, 3);
        cb_pop_front(20, 3);
    }
#else
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto weight_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto mean_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    constexpr auto rstd_args = TensorAccessorArgs<mean_args.next_compile_time_args_offset()>();
    constexpr auto pre_args = TensorAccessorArgs<rstd_args.next_compile_time_args_offset()>();
    constexpr auto grad_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(1));
    const auto weight = TensorAccessor(weight_args, get_arg_val<uint32_t>(2));
    const auto mean = TensorAccessor(mean_args, get_arg_val<uint32_t>(3));
    const auto rstd = TensorAccessor(rstd_args, get_arg_val<uint32_t>(4));
    const auto pre = TensorAccessor(pre_args, get_arg_val<uint32_t>(5));
    const auto grad = TensorAccessor(grad_args, get_arg_val<uint32_t>(6));
    constexpr uint32_t scale_bits = 0x3a803a80; // Packed BF16 1/1024
    generate_tile_with_packed_bfloat16_value(0, scale_bits);
    generate_tile_with_packed_bfloat16_value(21, 0x3f803f80);
    // Stream SiLU input blocks first so the math core can start while we fetch LayerNorm inputs.
    for (uint32_t col = 0; col < width; col += 4) {
        read_tiles_by_row<false>(17, pre, row * width + col, 4, bf16_bytes, 4);
        read_tiles_by_row(18, grad, row * width + col, 4, bf16_bytes, 4);
        cb_push_back(17, 4);
    }
    read_tiles_by_row<false>(4, rstd, row, 1, bf16_bytes, 1);
    read_tiles_by_row<false>(7, mean, row, 1, bf16_bytes, 1);
    read_tiles_by_row<false>(6, x, row * width, width, bf16_bytes, width);
    read_tiles_by_row(2, weight, 0, width, bf16_bytes, width);
    cb_push_back(4, 1);
    cb_push_back(7, 1);
    cb_push_back(6, width);
#endif
}
