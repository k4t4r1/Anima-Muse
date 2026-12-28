// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#include <immintrin.h>
#include <cstdint>
#include <cmath>
using H = uint16_t;
using F = __m512;
extern "C" void cblas_gemm_bf16bf16f32(int, int, int, int, int, int, float, const H *, int,
                                       const H *, int, float, float *, int);
inline F broadcast(float x) { return _mm512_set1_ps(x); }
// Same cubic approximation and rounding as ATen Vectorized<float>::fexp_u20.
inline F expo(F x) {
    F u = _mm512_mul_ps(x, broadcast(1.4426950408889634f));
    F r = u - _mm512_floor_ps(u);
    F v = _mm512_fmadd_ps(r, broadcast(-0.079204240219773236f), broadcast(-0.22433836478672356f));
    v = _mm512_fmadd_ps(r, v, broadcast(0.30354260500649682f));
    v = _mm512_fmadd_ps(r, v, broadcast(0.00010703434948458272f));
    F bits = _mm512_fmadd_ps(broadcast(8388608.f), u - v, broadcast(1065353216.f));
    return _mm512_castsi512_ps(_mm512_maskz_cvttps_epi32(
        _mm512_cmp_ps_mask(x, broadcast(-87.33654475f), _CMP_GE_OQ), bits));
}
template <int LEN> void cross(const H *q, const H *k, const H *v, H *out) {
    // Inputs contiguous in [tokens,16,128]. The last 448 K and V positions are zero.
    constexpr int M = 128, N = 64, D = 128, P = 16 * D;
#pragma omp parallel for num_threads(ANIMA_THREADS) schedule(dynamic, 1)
    for (int block = 0; block < 16 * 1792 / M; block++) {
        int head = block / (1792 / M);
        int start = block % (1792 / M) * M;
        int a = head * D + start * P;
        alignas(64) float scores[M * N], mix[M * D], inverse[M];
        alignas(64) H weights[M * N];
        cblas_gemm_bf16bf16f32(101, 111, 112, M, N, D, 1, q + a, P, k + head * D, P, 0, scores, N);
        for (int i = 0; i < M; i++) {
            F z[4], largest = broadcast(0.f);
            for (int j = 0; j < 4; j++) {
                z[j] = _mm512_load_ps(scores + i * N + 16 * j) * broadcast(0.08838834764831845f);
                largest = _mm512_max_ps(largest, z[j]);
            }
            F shift = broadcast(_mm512_reduce_max_ps(largest));
            F pad = expo(-shift);
            F sum[2] = {broadcast(0), broadcast(0)};
            for (int j = 0; j < 4; j++) {
                F prob = expo(z[j] - shift);
                _mm256_store_si256((__m256i *)(weights + i * N + 16 * j),
                                   (__m256i)_mm512_cvtneps_pbh(prob));
                sum[j % (LEN / 16)] += prob;
            }
            for (int j = N; j < 512; j += LEN) {
                sum[0] += pad;
                if (LEN == 32)
                    sum[1] += pad;
            }
            inverse[i] = 1.f / _mm512_reduce_add_ps(sum[0] + sum[1]);
        }
        cblas_gemm_bf16bf16f32(101, 111, 111, M, D, N, 1, weights, N, v + head * D, P, 0, mix, D);
        for (int i = 0; i < M; i++) {
            F inv = broadcast(inverse[i]);
            for (int j = 0; j < D; j += 16)
                _mm256_storeu_si256(
                    (__m256i *)(out + a + i * P + j),
                    (__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(mix + i * D + j) * inv));
        }
    }
}
extern "C" void attention(const H *q, const H *k, const H *v, H *out, int width) {
    if (width == 16)
        cross<16>(q, k, v, out);
    else
        cross<32>(q, k, v, out);
}

template <int B, bool FMA> void self(const H *q, const H *k, const H *v, H *out, int pitch) {
    constexpr int T = 1792, D = 128, N = 512;
#pragma omp parallel for num_threads(ANIMA_THREADS) schedule(dynamic, 1)
    for (int task = 0; task < 16 * (T / B); task++) {
        const int h = task / (T / B), row = (task % (T / B)) * B,
                  first = h * (pitch == D ? T * D : D);
        alignas(64) float scores[B * N], mix[B * D], den[B], top[B];
        alignas(64) H weight[B * N];
        for (int i = 0; i < B; i++) {
            den[i] = 0;
            top[i] = -INFINITY;
        }
        for (int start = 0; start < T; start += N) {
            const int n = start == 1536 ? 256 : 512;
            cblas_gemm_bf16bf16f32(101, 111, 112, B, n, D, 1, q + first + row * pitch, pitch,
                                   k + first + start * pitch, pitch, 0, scores, n);
            for (int i = 0; i < B; i++) {
                float *p = scores + i * n;
                F maxraw = broadcast(-INFINITY);
                for (int j = 0; j < n; j += 16)
                    maxraw = _mm512_max_ps(maxraw, _mm512_load_ps(p + j));
                float peak = std::max(top[i], _mm512_reduce_max_ps(maxraw) * 0.08838834764831845f);
                F ma = broadcast(peak);
                F a = broadcast(0), b = broadcast(0);
                for (int j = 0; j < n; j += 32) {
                    F x = expo(_mm512_load_ps(p + j) * broadcast(0.08838834764831845f) - ma);
                    F y = expo(_mm512_load_ps(p + j + 16) * broadcast(0.08838834764831845f) - ma);
                    a += x;
                    b += y;
                    _mm512_store_si512(weight + i * n + j, (__m512i)_mm512_cvtne2ps_pbh(y, x));
                }
                float sum = _mm512_reduce_add_ps(a + b);
                if (start) {
                    float r = std::exp(top[i] - peak);
                    den[i] = FMA ? std::fma(r, den[i], sum) : r * den[i] + sum;
                    for (int j = 0; j < D; j += 16) {
                        float *addr = mix + i * D + j;
                        _mm512_store_ps(addr, _mm512_load_ps(addr) * broadcast(r));
                    }
                } else
                    den[i] = sum;
                top[i] = peak;
            }
            cblas_gemm_bf16bf16f32(101, 111, 111, B, D, n, 1, weight, n, v + first + start * pitch,
                                   pitch, start ? 1 : 0, mix, D);
        }
        for (int i = 0; i < B; i++) {
            F inv = broadcast(1.f / den[i]);
            for (int j = 0; j < D; j += 16)
                _mm256_storeu_si256(
                    (__m256i *)(out + (row + i) * 2048 + h * D + j),
                    (__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(mix + i * D + j) * inv));
        }
    }
}
extern "C" void image_attention(const H *q, const H *k, const H *v, H *out, int pitch, int batch,
                                int fma) {
#define Run(B)                                                                                     \
    if (batch == B) {                                                                              \
        if (fma)                                                                                   \
            self<B, true>(q, k, v, out, pitch);                                                    \
        else                                                                                       \
            self<B, false>(q, k, v, out, pitch);                                                   \
    }
    Run(64) Run(128) Run(256)
}
#include "packed.h"
