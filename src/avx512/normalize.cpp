// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#include <immintrin.h>
#include <cstdint>
using U = uint16_t;
using F = __m512;
inline F load(const U *x) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)x)), 16));
}
inline F bf(F x) { return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(x)); }
inline void store(U *x, F v) { _mm256_storeu_si256((__m256i *)x, (__m256i)_mm512_cvtneps_pbh(v)); }
extern "C" void fused(U *__restrict z, const U *w, const float *cosine, const float *sine,
                      int count, int mode) {
#pragma omp parallel for num_threads(ANIMA_THREADS) schedule(dynamic, 128)
    for (int row = 0; row < count; row++) {
        U *x = z + row * 128;
        F v[8];
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++)
            v[j] = load(x + 16 * j);
        // Reproduce the CPU sum's four streams of eight lanes and serial finish.
        F s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
#pragma GCC unroll 4
        for (int j = 0; j < 8; j += 2) {
            s0 = _mm512_add_ps(s0, _mm512_mul_ps(v[j], v[j]));
            s1 = _mm512_add_ps(s1, _mm512_mul_ps(v[j + 1], v[j + 1]));
        }
        __m256 a = _mm256_add_ps(_mm512_castps512_ps256(s0), _mm512_extractf32x8_ps(s0, 1));
        a = _mm256_add_ps(a, _mm512_castps512_ps256(s1));
        a = _mm256_add_ps(a, _mm512_extractf32x8_ps(s1, 1));
        float sum = 0;
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++)
            sum += a[j];
        F inv = _mm512_set1_ps(1.f / __builtin_sqrtf(sum * (1.f / 128.f) + 1.e-6f));
#pragma GCC unroll 4
        for (int j = 0; j < 64; j += 16) {
            F u = _mm512_mul_ps(_mm512_mul_ps(v[j / 16], inv), load(w + j));
            F h = _mm512_mul_ps(_mm512_mul_ps(v[4 + j / 16], inv), load(w + 64 + j));
            if (cosine) {
                const auto offs = (row / 16) * 64 + j;
                F c = _mm512_loadu_ps(cosine + offs), s = _mm512_loadu_ps(sine + offs);
                F ua = bf(u), hb = bf(h);
                if (mode == 0) {
                    u = _mm512_fnmadd_ps(hb, s, _mm512_mul_ps(ua, c));
                    h = _mm512_fmadd_ps(ua, s, _mm512_mul_ps(hb, c));
                } else {
                    u = _mm512_sub_ps(_mm512_mul_ps(ua, c), _mm512_mul_ps(hb, s));
                    h = _mm512_add_ps(_mm512_mul_ps(hb, c), _mm512_mul_ps(ua, s));
                }
            }
            store(x + j, u);
            store(x + 64 + j, h);
        }
    }
}
