#include "resident_rodrigues_adjoint.hpp"

using namespace resident_rodrigues_adjoint;

void kernel_main() {
    constexpr uint32_t schedule = get_compile_time_arg_val(0);
    constexpr bool placed = schedule != 0;
    constexpr bool face_math = get_compile_time_arg_val(1);
    constexpr bool joint = schedule >= 2;
    constexpr bool rebuild = schedule == 3;
    constexpr bool carry = schedule == 4;
    constexpr uint32_t carry_count = carry ? get_compile_time_arg_val(2) : 0;
    constexpr uint32_t input_count = joint && !rebuild ? 34 + carry_count : placed ? 25 : 16;
    constexpr uint32_t output_count = joint ? 12 : 3;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t carry_mask = carry ? get_arg_val<uint32_t>(2) : 0;
    CircularBuffer input(in);
    CircularBuffer temporary(work);
    CircularBuffer radial_term(radial);
    CircularBuffer output(out);
    CircularBuffer gradient(rotation_grad);
    CircularBuffer expansion(expansion_cb);
    compute_kernel_hw_startup(in, out);
    copy_init(in);

    for (uint32_t tile = 0; tile < count; ++tile) {
        input.wait_front(input_count);
        output.reserve_back(output_count);
        run<schedule, face_math>(carry_mask, temporary, radial_term, gradient, expansion);
        output.push_back(output_count);
        input.pop_front(input_count);
    }
}
