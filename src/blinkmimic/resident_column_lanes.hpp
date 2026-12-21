#pragma once

namespace ckernel::sfpu::column_lanes {
constexpr auto bits = sfpi::DataLayout::U32;

// Each SFPU vector contains four rows of eight even or eight odd columns.
template <int Count>
sfpi_inline sfpi::vUInt rotate_right(sfpi::vUInt value) {
    if constexpr (Count == 0) {
        return value;
    } else {
        return rotate_right<Count - 1>(sfpi::vUInt(sfpi::subvec_shflror1(value)));
    }
}

template <int Face, int Parity, int Slots, int Base = 0>
sfpi_inline sfpi::vUInt load_columns(uint32_t band) {
    if constexpr (Face < 0 || Face >= 2 * Slots) {
        return sfpi::vUInt(0u);
    } else {
        constexpr uint32_t offset = (Base + Face / 2) * 32 + (Face % 2) * 8 + Parity;
        return sfpi::dst_reg[offset + 2 * band].mode<bits>();
    }
}

template <int Start, int Slots, int Base = 0>
sfpi_inline sfpi::vUInt range(uint32_t band) {
    constexpr int face = Start >= 0 ? Start / 16 : (Start - 15) / 16;
    constexpr int local = Start - 16 * face;
    constexpr int lane = local / 2;
    constexpr int parity = local % 2;
    auto lo = load_columns<face, parity, Slots, Base>(band);
    if constexpr (lane != 0) {
        lo = rotate_right<8 - lane>(lo);
        const auto hi = rotate_right<8 - lane>(load_columns<face + 1, parity, Slots, Base>(band));
        const sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
        v_if(col >= 8 - lane) { lo = hi; } v_endif;
    }
    return lo;
}

}
