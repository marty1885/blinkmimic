#include <array>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t in = 0, base_cb = 8, offset_cb = 9, dbase_cb = 10, doffset_cb = 11, out = 16;

enum class Formula { Zero, StaticDot, StaticAdjoint, Add, CrossAdd, MultiplyAdd, RotateA, RotateB, AccumulateSin,
                     AccumulateCos, AccumulateSpeed };
struct Plane { uint32_t cb; uint32_t index; };
constexpr Plane source(uint32_t index) { return {in, index}; }
constexpr Plane base(uint32_t index) { return {base_cb, index}; }
constexpr Plane offset(uint32_t index) { return {offset_cb, index}; }
constexpr Plane dbase(uint32_t index) { return {dbase_cb, index}; }
constexpr Plane doffset(uint32_t index) { return {doffset_cb, index}; }
}

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {
template <Formula F>
inline void fk_face(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
    for (uint32_t i = 0; i < 8; ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            if constexpr (F == Formula::Zero) {
                sfpi::dst_reg[lane] = sfpi::vFloat(0.0f);
            } else if constexpr (F == Formula::StaticDot || F == Formula::StaticAdjoint) {
                sfpi::vFloat dot = sfpi::vFloat(0.0f);
                {
                    const sfpi::vFloat value = sfpi::dst_reg[lane];
                    const sfpi::vFloat c = sfpi::as<sfpi::vFloat>(sfpi::vUInt(c0));
                    dot = value * c;
                }
                {
                    const sfpi::vFloat value = sfpi::dst_reg[lane + 32];
                    const sfpi::vFloat c = sfpi::as<sfpi::vFloat>(sfpi::vUInt(c1));
                    dot = dot + value * c;
                }
                {
                    const sfpi::vFloat value = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat c = sfpi::as<sfpi::vFloat>(sfpi::vUInt(c2));
                    dot = dot + value * c;
                }
                if constexpr (F == Formula::StaticAdjoint) {
                    const sfpi::vFloat value = sfpi::dst_reg[lane + 96];
                    const sfpi::vFloat c = sfpi::as<sfpi::vFloat>(sfpi::vUInt(c3));
                    dot = dot + value * c;
                }
                sfpi::dst_reg[lane] = dot;
            } else {
                const sfpi::vFloat x = sfpi::dst_reg[lane];
                const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
                if constexpr (F == Formula::Add) {
                    sfpi::dst_reg[lane] = x + y;
                } else if constexpr (F == Formula::CrossAdd || F == Formula::AccumulateSin ||
                                     F == Formula::AccumulateCos) {
                    const sfpi::vFloat z = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat u = sfpi::dst_reg[lane + 96];
                    const sfpi::vFloat v = sfpi::dst_reg[lane + 128];
                    if constexpr (F == Formula::AccumulateCos) {
                        sfpi::dst_reg[lane] = x + (y * u + z * v);
                    } else {
                        sfpi::dst_reg[lane] = x + (y * v - z * u);
                    }
                } else if constexpr (F == Formula::MultiplyAdd || F == Formula::AccumulateSpeed) {
                    const sfpi::vFloat z = sfpi::dst_reg[lane + 64];
                    sfpi::dst_reg[lane] = x + y * z;
                } else {
                    const sfpi::vFloat sine = sfpi::dst_reg[lane + 64];
                    const sfpi::vFloat cosine = sfpi::dst_reg[lane + 96];
                    if constexpr (F == Formula::RotateA) {
                        sfpi::dst_reg[lane] = x * cosine + y * sine;
                    } else {
                        sfpi::dst_reg[lane] = y * cosine - x * sine;
                    }
                }
            }
        }
        sfpi::dst_reg += 2;
    }
}
}
#endif

namespace {
struct Constants {
    uint32_t axis;
    uint32_t offset[3];
    uint32_t fixed[9];
};

template <Formula F>
ALWI void apply(uint32_t c0 = 0, uint32_t c1 = 0, uint32_t c2 = 0, uint32_t c3 = 0) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::fk_face<F>, 0, VectorMode::RC_custom, c0, c1, c2, c3)));
}

ALWI void load(Plane plane, uint32_t dst) { copy_tile(plane.cb, plane.index, dst); }

template <Formula F, size_t N>
void emit(const std::array<Plane, N>& planes, uint32_t target, uint32_t c0 = 0, uint32_t c1 = 0,
          uint32_t c2 = 0, uint32_t c3 = 0) {
    tile_regs_acquire();
    for (uint32_t i = 0; i < N; ++i) {
        load(planes[i], i);
    }
    apply<F>(c0, c1, c2, c3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, target);
    tile_regs_release();
}

ALWI void emit_copy(Plane field, uint32_t target) {
    tile_regs_acquire();
    load(field, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, target);
    tile_regs_release();
}

void prepare(const Constants& constants, CircularBuffer& basis, CircularBuffer& arm) {
    basis.reserve_back(9);
    arm.reserve_back(3);
    for (uint32_t i = 0; i < 3; ++i) {
        const auto row = std::array{source(3*i), source(3*i+1), source(3*i+2)};
        for (uint32_t j = 0; j < 3; ++j) {
            emit<Formula::StaticDot>(row, base_cb, constants.fixed[j], constants.fixed[j+3], constants.fixed[j+6]);
        }
        emit<Formula::StaticDot>(row, offset_cb, constants.offset[0], constants.offset[1], constants.offset[2]);
    }
    basis.push_back(9);
    arm.push_back(3);
    basis.wait_front(9);
    arm.wait_front(3);
}

template <Formula F>
void rotation_column(Plane j, Plane k, Plane sine, Plane cosine) {
    emit<F>(std::array{j, k, sine, cosine}, out);
}

void forward(const Constants& constants) {
    constexpr uint32_t parent_p = 9, parent_v = 12, parent_w = 15, sine = 18, cosine = 19, speed = 20;
    const uint32_t axis = constants.axis;
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::Add>(std::array{source(parent_p+i), offset(i)}, out);
    }
    const uint32_t j = (axis + 1) % 3, k = (axis + 2) % 3;
    for (uint32_t row = 0; row < 3; ++row) {
        for (uint32_t col = 0; col < 3; ++col) {
            if (col == axis) {
                emit_copy(base(3*row+axis), out);
            } else if (col == j) {
                rotation_column<Formula::RotateA>(base(3*row+j), base(3*row+k), source(sine), source(cosine));
            } else {
                rotation_column<Formula::RotateB>(base(3*row+j), base(3*row+k), source(sine), source(cosine));
            }
        }
    }
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t y = (i + 1) % 3, z = (i + 2) % 3;
        emit<Formula::CrossAdd>(std::array{source(parent_v+i), source(parent_w+y), source(parent_w+z),
                                           offset(y), offset(z)}, out);
    }
    for (uint32_t i = 0; i < 3; ++i) {
        emit<Formula::MultiplyAdd>(std::array{source(parent_w+i), base(3*i+axis), source(speed)}, out);
    }
}

template <Formula F>
void aggregate_hinge(uint32_t j, uint32_t k, uint32_t axis) {
    constexpr uint32_t gr = 18, gw = 30;
    tile_regs_acquire();
    apply<Formula::Zero>();
    for (uint32_t row = 0; row < 3; ++row) {
        if constexpr (F == Formula::AccumulateSpeed) {
            load(source(gw+row), 1);
            load(base(3*row+axis), 2);
        } else {
            load(source(gr+3*row+j), 1);
            load(source(gr+3*row+k), 2);
            load(base(3*row+j), 3);
            load(base(3*row+k), 4);
        }
        apply<F>();
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
}

void backward(const Constants& constants, CircularBuffer& basis_grad, CircularBuffer& arm_grad) {
    constexpr uint32_t parent_w = 9, sine = 12, cosine = 13, speed = 14;
    constexpr uint32_t gp = 15, gr = 18, gv = 27, gw = 30;
    const uint32_t axis = constants.axis, j = (axis + 1) % 3, k = (axis + 2) % 3;
    basis_grad.reserve_back(9);
    arm_grad.reserve_back(3);
    for (uint32_t row = 0; row < 3; ++row) {
        for (uint32_t col = 0; col < 3; ++col) {
            if (col == axis) {
                emit<Formula::MultiplyAdd>(std::array{source(gr+3*row+axis), source(gw+row), source(speed)}, dbase_cb);
            } else if (col == j) {
                emit<Formula::RotateB>(std::array{source(gr+3*row+k), source(gr+3*row+j), source(sine), source(cosine)}, dbase_cb);
            } else {
                emit<Formula::RotateA>(std::array{source(gr+3*row+k), source(gr+3*row+j), source(sine), source(cosine)}, dbase_cb);
            }
        }
    }
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t y = (i + 1) % 3, z = (i + 2) % 3;
        emit<Formula::CrossAdd>(std::array{source(gp+i), source(gv+y), source(gv+z),
                                           source(parent_w+y), source(parent_w+z)}, doffset_cb);
    }
    basis_grad.push_back(9);
    arm_grad.push_back(3);
    basis_grad.wait_front(9);
    arm_grad.wait_front(3);
    for (uint32_t row = 0; row < 3; ++row) {
        const auto inputs = std::array{dbase(3*row), dbase(3*row+1), dbase(3*row+2), doffset(row)};
        for (uint32_t col = 0; col < 3; ++col) {
            emit<Formula::StaticAdjoint>(inputs, out, constants.fixed[3*col], constants.fixed[3*col+1],
                                        constants.fixed[3*col+2], constants.offset[col]);
        }
    }
    arm_grad.pop_front(3);
    basis_grad.pop_front(9);
    for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t y = (i + 1) % 3, z = (i + 2) % 3;
        emit<Formula::CrossAdd>(std::array{source(gw+i), offset(y), offset(z), source(gv+y), source(gv+z)}, out);
    }
    aggregate_hinge<Formula::AccumulateSin>(j, k, axis);
    aggregate_hinge<Formula::AccumulateCos>(j, k, axis);
    aggregate_hinge<Formula::AccumulateSpeed>(j, k, axis);
}
}

void kernel_main() {
    constexpr bool reverse = get_compile_time_arg_val(0);
    constexpr uint32_t pages_per_body = get_compile_time_arg_val(1);
    constexpr uint32_t input_count = reverse ? 33 : 21;
    constexpr uint32_t output_count = reverse ? 15 : 18;
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    CircularBuffer input(in), output(out), basis(base_cb), arm(offset_cb);
    CircularBuffer basis_grad(dbase_cb), arm_grad(doffset_cb);
    compute_kernel_hw_startup(in, out);
    copy_init(in);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t work = start; work < start + count; ++work) {
        const uint32_t body = work / (2 * pages_per_body);
        const uint32_t position = 2 + 13 * body;
        Constants constants;
        constants.axis = get_arg_val<uint32_t>(position);
        for (uint32_t i = 0; i < 3; ++i) {
            constants.offset[i] = get_arg_val<uint32_t>(position+1+i);
        }
        for (uint32_t i = 0; i < 9; ++i) {
            constants.fixed[i] = get_arg_val<uint32_t>(position+4+i);
        }
        input.wait_front(input_count);
        output.reserve_back(output_count);
        prepare(constants, basis, arm);
        if constexpr (reverse) {
            backward(constants, basis_grad, arm_grad);
        } else {
            forward(constants);
        }
        arm.pop_front(3);
        basis.pop_front(9);
        output.push_back(output_count);
        input.pop_front(input_count);
    }
}
