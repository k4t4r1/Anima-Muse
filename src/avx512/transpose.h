// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <omp.h>
using I = __m512i;
using F = __m512;
using U = uint16_t;

// Transpose 16x16 pairs of consecutive BF16 elements for VDPBF16PS.
template <int R, int STRIDE> inline void transpose16(const U *src, int pitch, U *out) {
    I a[16], b[16], c[16], d[16];
#pragma GCC unroll 16
    for (int i = 0; i < 16; i++)
        a[i] = i < R ? _mm512_loadu_si512(src + i * pitch) : _mm512_setzero_si512();
#pragma GCC unroll 8
    for (int i = 0; i < 16; i += 2) {
        b[i] = _mm512_unpacklo_epi32(a[i], a[i + 1]);
        b[i + 1] = _mm512_unpackhi_epi32(a[i], a[i + 1]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 16; i += 4) {
        c[i] = _mm512_unpacklo_epi64(b[i], b[i + 2]);
        c[i + 1] = _mm512_unpackhi_epi64(b[i], b[i + 2]);
        c[i + 2] = _mm512_unpacklo_epi64(b[i + 1], b[i + 3]);
        c[i + 3] = _mm512_unpackhi_epi64(b[i + 1], b[i + 3]);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        d[i] = _mm512_shuffle_i32x4(c[i], c[i + 4], 0x44);
        d[i + 4] = _mm512_shuffle_i32x4(c[i], c[i + 4], 0xee);
        d[i + 8] = _mm512_shuffle_i32x4(c[i + 8], c[i + 12], 0x44);
        d[i + 12] = _mm512_shuffle_i32x4(c[i + 8], c[i + 12], 0xee);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            _mm512_mask_storeu_epi32(out + (2 * i + j) * STRIDE, (__mmask16)((1u << R) - 1),
                                     _mm512_shuffle_i32x4(d[i + j], d[i + 8 + j], 0x88));
            _mm512_mask_storeu_epi32(out + (2 * i + 4 + j) * STRIDE, (__mmask16)((1u << R) - 1),
                                     _mm512_shuffle_i32x4(d[i + j], d[i + 8 + j], 0xdd));
        }
    }
}
