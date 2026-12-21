#include "resident_rodrigues_forward.hpp"

void kernel_main() {
    constexpr uint32_t schedule = get_compile_time_arg_val(0);
    constexpr bool compose = schedule != 0;
    constexpr bool face_math = get_compile_time_arg_val(1);
    constexpr bool keep_expansion = !get_compile_time_arg_val(2);
    constexpr uint32_t output_count = compose && keep_expansion ? 22 : 13;
    const uint32_t count = get_arg_val<uint32_t>(0);
    CircularBuffer input(0);
    CircularBuffer output(16);
    CircularBuffer expansion(8);
    CircularBuffer coefficients(9);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t tile = 0; tile < count; ++tile) {
        input.wait_front(compose ? 12 : 3);
        output.reserve_back(output_count);
        rodrigues_forward<schedule, face_math, keep_expansion, 0, 3>(expansion, coefficients);
        output.push_back(output_count);
        input.pop_front(compose ? 12 : 3);
    }
}
