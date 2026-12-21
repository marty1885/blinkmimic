#include <array>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef FUSED_MOTION_ROTATION
#include "resident_rodrigues_forward.hpp"
#endif
#ifdef FUSED_GEOMETRY_REVERSE
#include "resident_rodrigues_adjoint.hpp"
#endif

namespace {
enum class Formula {
    Dot, DotAdd, Drift, PositionX, PositionY, PositionZ,
    LinearAdjoint, LinearZAdjoint, AngularAdjoint, YawInputX, YawInputY, YawAdjointC, YawAdjointS,
};

struct Operand {
    uint32_t buffer;
    uint32_t index;
};

constexpr uint32_t input_cb = 0;
constexpr uint32_t velocity_cb = 8;
constexpr uint32_t angular_cb = 9;
constexpr uint32_t linear_cb = 10;
constexpr uint32_t angles_cb = 11;
constexpr uint32_t output_cb = 16;
#ifdef FUSED_GEOMETRY_REVERSE
constexpr uint32_t matrix_adjoint_cb = 17;
constexpr uint32_t matrix_carries = get_compile_time_arg_val(2);
constexpr uint32_t motion_input = 34 + matrix_carries;
#endif
}

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <Formula F>
inline void motion_face(uint32_t first_weight, uint32_t second_weight) {
    for (uint32_t i = 0; i < 4; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            if constexpr (F == Formula::Dot || F == Formula::DotAdd || F == Formula::AngularAdjoint) {
                sfpi::vFloat dot = sfpi::vFloat(0.0f);
#pragma GCC unroll 3
                for (uint32_t k = 0; k < 3; ++k) {
                    const sfpi::vFloat lhs = sfpi::dst_reg[lane + 32 * k];
                    const sfpi::vFloat rhs = sfpi::dst_reg[lane + 96 + 32 * k];
                    dot = dot + lhs * rhs;
                }
                if constexpr (F == Formula::Dot) {
                    sfpi::dst_reg[lane] = dot;
                } else {
                    const sfpi::vFloat base = sfpi::dst_reg[lane + 192];
                    if constexpr (F == Formula::DotAdd) {
                        sfpi::dst_reg[lane] = base + dot;
                    } else {
                        const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(first_weight));
                        sfpi::dst_reg[lane] = base + a * dot;
                    }
                }
            } else if constexpr (F == Formula::Drift) {
                const sfpi::vFloat x = sfpi::dst_reg[lane];
                const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(first_weight));
                const sfpi::vFloat b = sfpi::as<sfpi::vFloat>(sfpi::vUInt(second_weight));
                sfpi::dst_reg[lane] = x * a + y * b;
            } else if constexpr (F == Formula::PositionX || F == Formula::PositionY) {
                {
                    const sfpi::vFloat dx = sfpi::dst_reg[lane + 32];
                    const sfpi::vFloat dy = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat c = sfpi::dst_reg[lane + 96];
                    const sfpi::vFloat s = sfpi::dst_reg[lane + 128];
                    if constexpr (F == Formula::PositionX) {
                        sfpi::dst_reg[lane + 32] = c * dx - s * dy;
                    } else {
                        sfpi::dst_reg[lane + 32] = s * dx + c * dy;
                    }
                    sfpi::dst_reg[lane + 64] = c * c + s * s;
                }
                {
                    const sfpi::vFloat previous = sfpi::dst_reg[lane + 160];
                    const sfpi::vFloat next = sfpi::dst_reg[lane + 192];
                    const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(first_weight));
                    const sfpi::vFloat b = sfpi::as<sfpi::vFloat>(sfpi::vUInt(second_weight));
                    sfpi::dst_reg[lane + 96] = previous * a + next * b;
                }
                const sfpi::vFloat position = sfpi::dst_reg[lane];
                const sfpi::vFloat translated = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat gain = sfpi::dst_reg[lane + 64];
                const sfpi::vFloat drift = sfpi::dst_reg[lane + 96];
                sfpi::dst_reg[lane] = position + (translated + gain * drift);
            } else if constexpr (F == Formula::PositionZ) {
                {
                    const sfpi::vFloat previous = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat next = sfpi::dst_reg[lane + 96];
                    const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(first_weight));
                    const sfpi::vFloat b = sfpi::as<sfpi::vFloat>(sfpi::vUInt(second_weight));
                    sfpi::dst_reg[lane + 64] = previous * a + next * b;
                }
                const sfpi::vFloat position = sfpi::dst_reg[lane];
                const sfpi::vFloat delta = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat drift = sfpi::dst_reg[lane + 64];
                sfpi::dst_reg[lane] = position + (delta + drift);
            } else if constexpr (F == Formula::LinearAdjoint || F == Formula::LinearZAdjoint) {
                if constexpr (F == Formula::LinearAdjoint) {
                    const sfpi::vFloat c = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat s = sfpi::dst_reg[lane + 96];
                    const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                    sfpi::dst_reg[lane + 32] = (c * c + s * s) * y;
                }
                const sfpi::vFloat x = sfpi::dst_reg[lane];
                const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vUInt(first_weight));
                sfpi::dst_reg[lane] = x + a * y;
            } else if constexpr (F == Formula::YawInputX || F == Formula::YawInputY) {
                const sfpi::vFloat x = sfpi::dst_reg[lane];
                const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                const sfpi::vFloat c = sfpi::dst_reg[lane + 64];
                const sfpi::vFloat s = sfpi::dst_reg[lane + 96];
                if constexpr (F == Formula::YawInputX) {
                    sfpi::dst_reg[lane] = c * x + s * y;
                } else {
                    sfpi::dst_reg[lane] = c * y - s * x;
                }
            } else {
                {
                    const sfpi::vFloat x = sfpi::dst_reg[lane];
                    const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                    const sfpi::vFloat vx = sfpi::dst_reg[lane + 128];
                    const sfpi::vFloat vy = sfpi::dst_reg[lane + 160];
                    sfpi::dst_reg[lane + 128] = x * vx + y * vy;
                }
                {
                    const sfpi::vFloat x = sfpi::dst_reg[lane];
                    const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                    const sfpi::vFloat dx = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat dy = sfpi::dst_reg[lane + 96];
                    if constexpr (F == Formula::YawAdjointC) {
                        sfpi::dst_reg[lane] = x * dx + y * dy;
                    } else {
                        sfpi::dst_reg[lane] = y * dx - x * dy;
                    }
                }
                const sfpi::vFloat turn = sfpi::dst_reg[lane];
                const sfpi::vFloat drift = sfpi::dst_reg[lane + 128];
                const sfpi::vFloat heading = sfpi::dst_reg[lane + 192];
                sfpi::dst_reg[lane] = turn + (heading * 2.0f) * drift;
            }
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

namespace {
struct GradientCarry {
    uint32_t mask;
    uint32_t input_index;
#ifdef FUSED_GEOMETRY_REVERSE
    uint32_t matrix_index = 0;
#endif

    void apply(uint32_t value, uint32_t scratch) {
#ifdef FUSED_GEOMETRY_REVERSE
        if (matrix_index < 9) {
            copy_tile(matrix_adjoint_cb, matrix_index++, scratch);
            add_binary_tile_init();
            add_binary_tile(scratch, value, value);
            return;
        }
#endif
        if (mask & 1u) {
            copy_tile(input_cb, input_index++, scratch);
            add_binary_tile_init();
            add_binary_tile(scratch, value, value);
        }
        mask >>= 1;
    }
};

template <Formula F, size_t N>
void emit(const std::array<Operand, N>& operands, uint32_t target, uint32_t a = 0, uint32_t b = 0,
          bool also_output = false, GradientCarry* carry = nullptr) {
    tile_regs_acquire();
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(operands[i].buffer, operands[i].index, i);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::motion_face<F>, 0, VectorMode::RC_custom, a, b)));
    if (carry != nullptr) {
        carry->apply(0, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, target);
    if (also_output) {
        pack_tile(0, output_cb);
    }
    tile_regs_release();
}

constexpr Operand in(uint32_t index) {
#ifdef FUSED_GEOMETRY_REVERSE
    if (index < 9) {
        return {input_cb, 3 + index};
    }
    if (index >= 38 && index < 41) {
        return {angles_cb, index - 38};
    }
    return {input_cb, motion_input + index - (index < 38 ? 9 : 12)};
#else
    return {input_cb, index};
#endif
}
constexpr Operand velocity(uint32_t index) { return {velocity_cb, index}; }
constexpr Operand angular(uint32_t index) { return {angular_cb, index}; }
constexpr Operand linear(uint32_t index) { return {linear_cb, index}; }

template <bool RouteAngles>
void forward(uint32_t a, uint32_t b, CircularBuffer& velocities, CircularBuffer& drift) {
    constexpr uint32_t dv = 9, dw = 12, v = 15, w = 18, p = 21, dp = 24, angle = 27, c = 30, s = 31;
    velocities.reserve_back(6);
    for (uint32_t vector = 0; vector < 2; ++vector) {
        const uint32_t delta = vector == 0 ? dv : dw;
        const uint32_t old = vector == 0 ? v : w;
        for (uint32_t i = 0; i < 3; ++i) {
            emit<Formula::DotAdd>(
                std::array{in(3*i), in(3*i+1), in(3*i+2), in(delta), in(delta+1), in(delta+2), in(old+i)},
                velocity_cb, 0, 0, true);
        }
    }
    velocities.push_back(6);
    velocities.wait_front(6);
    drift.reserve_back(3);
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::Drift>(std::array{in(w+i), velocity(3+i)}, angular_cb, a, b);
    }
    drift.push_back(3);
    drift.wait_front(3);
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::DotAdd>(
            std::array{in(i), in(i+3), in(i+6), angular(0), angular(1), angular(2), in(angle+i)},
            RouteAngles ? angles_cb : output_cb, 0, 0, RouteAngles);
    }
    emit<Formula::PositionX>(std::array{in(p), in(dp), in(dp+1), in(c), in(s), in(v), velocity(0)}, output_cb, a, b);
    emit<Formula::PositionY>(std::array{in(p+1), in(dp), in(dp+1), in(c), in(s), in(v+1), velocity(1)}, output_cb, a, b);
    emit<Formula::PositionZ>(std::array{in(p+2), in(dp+2), in(v+2), velocity(2)}, output_cb, a, b);
    drift.pop_front(3);
    velocities.pop_front(6);
}

void linear_adjoint(uint32_t i, uint32_t base, uint32_t gp, uint32_t c, uint32_t s, uint32_t target, uint32_t weight) {
    if (i == 2) {
        emit<Formula::LinearZAdjoint>(std::array{in(base), in(gp+i)}, target, weight);
    } else {
        emit<Formula::LinearAdjoint>(std::array{in(base), in(gp+i), in(c), in(s)}, target, weight);
    }
}

void backward(uint32_t a, uint32_t b, CircularBuffer& velocities, CircularBuffer& drift, CircularBuffer& pv,
              GradientCarry* carry) {
    constexpr uint32_t dv = 9, dw = 12, v = 15, w = 18, dp = 21, c = 24, s = 25;
    constexpr uint32_t next_v = 26, next_w = 29, gv = 32, gw = 35, ga = 38, gp = 41;
    velocities.reserve_back(6);
    for (uint32_t i = 0; i < 3; ++i) {
        linear_adjoint(i, gv+i, gp, c, s, velocity_cb, b);
    }
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::AngularAdjoint>(
            std::array{in(3*i), in(3*i+1), in(3*i+2), in(ga), in(ga+1), in(ga+2), in(gw+i)}, velocity_cb, b);
    }
    velocities.push_back(6);
    velocities.wait_front(6);

    drift.reserve_back(3);
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::Drift>(std::array{in(w+i), in(next_w+i)}, angular_cb, a, b);
    }
    drift.push_back(3);
    drift.wait_front(3);
    for (uint32_t i = 0; i < 3; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            emit<Formula::Dot>(
                std::array{velocity(i), velocity(3+i), angular(i), in(dv+j), in(dw+j), in(ga+j)}, output_cb, 0, 0, false, carry);
        }
    }
    drift.pop_front(3);
    for (uint32_t offset = 0; offset < 6; offset += 3) {
        for (uint32_t i = 0; i < 3; ++i) {
            emit<Formula::Dot>(std::array{
                in(i), in(i+3), in(i+6), velocity(offset), velocity(offset+1), velocity(offset+2)}, output_cb, 0, 0, false, carry);
        }
    }
    for (uint32_t i = 0; i < 3; ++i) {
        if (i == 2) {
            emit<Formula::LinearZAdjoint>(std::array{velocity(i), in(gp+i)}, output_cb, a, 0, false, carry);
        } else {
            emit<Formula::LinearAdjoint>(std::array{velocity(i), in(gp+i), in(c), in(s)}, output_cb, a, 0, false, carry);
        }
    }
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::AngularAdjoint>(
            std::array{in(3*i), in(3*i+1), in(3*i+2), in(ga), in(ga+1), in(ga+2), velocity(3+i)}, output_cb, a, 0, false, carry);
    }
    velocities.pop_front(6);
    emit<Formula::YawInputX>(std::array{in(gp), in(gp+1), in(c), in(s)}, output_cb, 0, 0, false, carry);
    emit<Formula::YawInputY>(std::array{in(gp), in(gp+1), in(c), in(s)}, output_cb, 0, 0, false, carry);
    pv.reserve_back(2);
    for (uint32_t i = 0; i < 2; ++i) {
        emit<Formula::Drift>(std::array{in(v+i), in(next_v+i)}, linear_cb, a, b);
    }
    pv.push_back(2);
    pv.wait_front(2);
    emit<Formula::YawAdjointC>(std::array{in(gp), in(gp+1), in(dp), in(dp+1), linear(0), linear(1), in(c)}, output_cb, 0, 0, false, carry);
    emit<Formula::YawAdjointS>(std::array{in(gp), in(gp+1), in(dp), in(dp+1), linear(0), linear(1), in(s)}, output_cb, 0, 0, false, carry);
    pv.pop_front(2);
}
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t accumulators = get_compile_time_arg_val(1);
#ifdef FUSED_MOTION_ROTATION
    constexpr bool keep_expansion = get_compile_time_arg_val(2);
    constexpr uint32_t rotation_outputs = keep_expansion ? 22 : 13;
    CircularBuffer angles(angles_cb);
#else
    constexpr uint32_t rotation_outputs = 0;
#endif
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t a = get_arg_val<uint32_t>(2);
    const uint32_t b = get_arg_val<uint32_t>(3);
    const uint32_t mask = accumulators ? get_arg_val<uint32_t>(4) : 0;
    CircularBuffer input(input_cb);
    CircularBuffer output(output_cb);
    CircularBuffer velocities(velocity_cb);
    CircularBuffer drift(angular_cb);
    CircularBuffer pv(linear_cb);
    compute_kernel_hw_startup(input_cb, output_cb);
    copy_init(input_cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));

#ifdef FUSED_GEOMETRY_REVERSE
    static_assert(reverse);
    CircularBuffer angles(angles_cb);
    CircularBuffer matrix(matrix_adjoint_cb);
    CircularBuffer temporary(resident_rodrigues_adjoint::work);
    CircularBuffer radial(resident_rodrigues_adjoint::radial);
    CircularBuffer rotation_grad(resident_rodrigues_adjoint::rotation_grad);
    CircularBuffer expansion(resident_rodrigues_adjoint::expansion_cb);
    const uint32_t matrix_mask = matrix_carries ? get_arg_val<uint32_t>(5) : 0;
    constexpr uint32_t input_count = motion_input + 32 + accumulators;

    for (uint32_t tile = 0; tile < count; ++tile) {
        input.wait_front(input_count);
        output.reserve_back(28);
        angles.reserve_back(3);
        matrix.reserve_back(9);
        resident_rodrigues_adjoint::run<matrix_carries ? 4 : 2, true, matrix_adjoint_cb, angles_cb>(
            matrix_mask, temporary, radial, rotation_grad, expansion);
        angles.push_back(3);
        matrix.push_back(9);
        angles.wait_front(3);
        matrix.wait_front(9);
        GradientCarry carry{mask, motion_input + 32};
        backward(a, b, velocities, drift, pv, &carry);
        matrix.pop_front(9);
        angles.pop_front(3);
        output.push_back(28);
        input.pop_front(input_count);
    }
#else
    for (uint32_t tile = 0; tile < count; ++tile) {
        input.wait_front(reverse ? 44 + accumulators : 32);
        output.reserve_back(reverse ? 25 : 12 + rotation_outputs);
        if constexpr (reverse) {
            GradientCarry carry{mask, 44};
            backward(a, b, velocities, drift, pv, accumulators ? &carry : nullptr);
        } else {
#ifdef FUSED_MOTION_ROTATION
            angles.reserve_back(3);
            forward<true>(a, b, velocities, drift);
            angles.push_back(3);
            angles.wait_front(3);
            rodrigues_forward<2, true, keep_expansion, angles_cb, 0>(velocities, drift);
            angles.pop_front(3);
#else
            forward<false>(a, b, velocities, drift);
#endif
        }
        output.push_back(reverse ? 25 : 12 + rotation_outputs);
        input.pop_front(reverse ? 44 + accumulators : 32);
    }
#endif
}
