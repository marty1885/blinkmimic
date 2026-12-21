#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat sine_range_reduced(sfpi::vFloat radians) {
    const sfpi::vFloat turns = radians * 0.318309886183791f;
    const auto cycles = sfpi::convert<sfpi::vSMag16>(turns, sfpi::RoundMode::Nearest);
    const sfpi::vFloat reduced =
        (turns - sfpi::convert<sfpi::vFloat>(cycles, sfpi::RoundMode::Nearest)) * 3.141592653589793f;
    const sfpi::vFloat square = reduced * reduced;
    sfpi::vFloat sine =
        (((((-2.50521084e-8f * square + 2.75573192e-6f) * square - 1.98412698e-4f) *
               square + 8.33333333e-3f) * square - 1.66666667e-1f) * square + 1.0f) * reduced;
    v_if((cycles & 1) != 0) {
        sine = -sine;
    }
    v_endif;
    return sine;
}

sfpi_inline sfpi::vFloat inverse_sqrt(sfpi::vFloat value) {
    const sfpi::vUInt seed = sfpi::as<sfpi::vUInt>(sfpi::vFloat(sfpi::sFloat16b(0x5f37)));
    sfpi::vFloat inv = sfpi::as<sfpi::vFloat>(seed - (sfpi::as<sfpi::vUInt>(value) >> 1));
    const sfpi::vFloat half = value * -0.5f;
#pragma GCC unroll 3
    for (uint32_t step = 0; step < 3; ++step) {
        inv = ((inv * inv) * half + 1.5f) * inv;
    }
    return inv;
}

sfpi_inline sfpi::vFloat angle_squared(uint32_t lane) {
    const sfpi::vFloat x = sfpi::dst_reg[lane];
    const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
    const sfpi::vFloat z = sfpi::dst_reg[lane + 64];
    return x * x + y * y + z * z;
}

// The fourth DST tile is an explicit spill slot for the first coefficient.
// Reload the rotation vector only after the trigonometric temporaries die.
template <int Row, uint32_t Schedule>
inline void rodrigues_row() {
#pragma GCC unroll 1
    for (uint32_t i = 0; i < (Schedule == 2 ? 4 : Schedule == 1 ? 8 : 16); ++i) {
#pragma GCC unroll 2
        for (uint32_t lane = 0; lane < 2; ++lane) {
            sfpi::vFloat b;
            if constexpr (Schedule != 0 && Row < 3) {
                b = sfpi::dst_reg[lane + 128];
            } else {
                {
                    const sfpi::vFloat safe = angle_squared(lane) + 1.0e-12f;
                    const sfpi::vFloat inv = inverse_sqrt(safe);
                    sfpi::dst_reg[lane + 96] = sine_range_reduced(safe * inv) * inv;
                }
                const sfpi::vFloat safe = angle_squared(lane) + 1.0e-12f;
                const sfpi::vFloat inv = inverse_sqrt(safe);
                const sfpi::vFloat half_sinc = sine_range_reduced(safe * inv * 0.5f) * (inv * 2.0f);
                b = (half_sinc * half_sinc) * 0.5f;
            }
            const sfpi::vFloat a = sfpi::dst_reg[lane + 96];
            const sfpi::vFloat x = sfpi::dst_reg[lane];
            const sfpi::vFloat y = sfpi::dst_reg[lane + 32];
            const sfpi::vFloat z = sfpi::dst_reg[lane + 64];
            if constexpr (Row == 0) {
                sfpi::dst_reg[lane] = 1.0f - (y * y + z * z) * b;
                sfpi::dst_reg[lane + 32] = (x * y) * b - a * z;
                sfpi::dst_reg[lane + 64] = (x * z) * b + a * y;
            } else if constexpr (Row == 1) {
                sfpi::dst_reg[lane] = (x * y) * b + a * z;
                sfpi::dst_reg[lane + 32] = 1.0f - (x * x + z * z) * b;
                sfpi::dst_reg[lane + 64] = (y * z) * b - a * x;
            } else if constexpr (Row == 2) {
                sfpi::dst_reg[lane] = (x * z) * b - a * y;
                sfpi::dst_reg[lane + 32] = (y * z) * b + a * x;
                sfpi::dst_reg[lane + 64] = 1.0f - (x * x + y * y) * b;
            } else {
                const sfpi::vFloat theta2 = angle_squared(lane);
                const sfpi::vFloat safe = theta2 + 1.0e-12f;
                const sfpi::vFloat inv = inverse_sqrt(safe);
                const sfpi::vFloat inv_square = inv * inv;
                const sfpi::vFloat cos_theta = 1.0f - b * safe;
                sfpi::vFloat da = (cos_theta - a) * (inv_square * 0.5f);
                sfpi::vFloat db = (a * 0.5f - b) * inv_square;
                v_if(theta2 < 0.01f) {
                    da = theta2 * (1.0f / 60.0f) - 1.0f / 6.0f;
                    db = theta2 * (1.0f / 360.0f) - 1.0f / 24.0f;
                }
                v_endif;
                sfpi::dst_reg[lane] = a;
                sfpi::dst_reg[lane + 32] = b;
                sfpi::dst_reg[lane + 64] = da;
                sfpi::dst_reg[lane + 96] = db;
            }
        }
        sfpi::dst_reg += 2;
        if constexpr (Schedule == 1) {
            // A [rows, 1] tile has data in the top-left and bottom-left faces.
            if (i == 3) {
#pragma GCC unroll 4
                for (uint32_t skip = 0; skip < 4; ++skip) {
                    sfpi::dst_reg += 2;
                }
            }
        }
    }
}
}
#endif
