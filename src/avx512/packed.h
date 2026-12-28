// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// For the 1792-token, 16-head BF16 image attention in the 512x896 pipeline.
// Reuse each head's K/V packing across queries. Scratch is drawn from the
// projection arena below the QKV and output slots.
#include "transpose.h"
#include <algorithm>
namespace packed {
constexpr int T = 1792, D = 128, P = 16 * D, N = 512, B = 64;
constexpr int W = 32;
inline int workers() { return std::min(16, ANIMA_THREADS); }
// K, V, query, BF16 weights, FP32 scores and FP32 mix, in BF16 words.
constexpr int pad = 2 * T * D + B * D + B * N * 3 + B * D * 2;
static_assert(pad % 32 == 0);
extern "C" int anima_attention_words() { return workers() * pad; }
static_assert(T % B == 0 && B % 8 == 0 && T % W == 0);

inline void pack(const H *k, const H *v, H *kp, H *vp) {
    // VDPBF16PS adds the high half first. Exchange each pair so that the
    // FP32 sum follows logical order 0,1,..., as in the reference BLAS.
    const I lo =
        _mm512_setr_epi32(0x00000020, 0x00010021, 0x00020022, 0x00030023, 0x00040024, 0x00050025,
                          0x00060026, 0x00070027, 0x00080028, 0x00090029, 0x000a002a, 0x000b002b,
                          0x000c002c, 0x000d002d, 0x000e002e, 0x000f002f);
    const I hi = _mm512_add_epi16(lo, _mm512_set1_epi16(16));
    for (int r = 0; r < T; r += W) {
        for (int j = 0; j < D; j += 32) {
            H *z = kp + r * D + j * W;
            transpose16<16, 64>(k + r * P + j, P, z);
            transpose16<16, 64>(k + (r + 16) * P + j, P, z + 32);
            for (int l = 0; l < 32 * W; l += 32)
                _mm512_store_si512(z + l, _mm512_rol_epi32(_mm512_load_si512(z + l), 16));
        }
        for (int i = r; i < r + W; i += 2) {
            for (int j = 0; j < D; j += W) {
                I a = _mm512_loadu_si512(v + i * P + j);
                I b = _mm512_loadu_si512(v + (i + 1) * P + j);
                H *z = vp + j * T + i * W;
                _mm512_store_si512(z, _mm512_permutex2var_epi16(a, lo, b));
                _mm512_store_si512(z + 32, _mm512_permutex2var_epi16(a, hi, b));
            }
        }
    }
}

template <int K, bool add>
inline __attribute__((always_inline)) void product(const H *__restrict x, const H *__restrict w,
                                                   float *__restrict y, int ldx, int ldy) {
    for (int i = 0; i < B; i += 8) {
        F a[8], b[8];
#pragma GCC unroll 8
        for (int r = 0; r < 8; r++)
            a[r] = b[r] = _mm512_setzero_ps();
#pragma GCC unroll 2
        for (int j = 0; j < K; j += 2) {
            __m512bh l = (__m512bh)_mm512_load_si512(w + j * W);
            __m512bh h = (__m512bh)_mm512_load_si512(w + j * W + 32);
#pragma GCC unroll 8
            for (int r = 0; r < 8; r++) {
                int pair;
                memcpy(&pair, x + (i + r) * ldx + j, sizeof(pair));
                __m512bh u = (__m512bh)_mm512_set1_epi32(pair);
                a[r] = _mm512_dpbf16_ps(a[r], u, l);
                b[r] = _mm512_dpbf16_ps(b[r], u, h);
            }
        }
#pragma GCC unroll 8
        for (int r = 0; r < 8; r++) {
            float *z = y + (i + r) * ldy;
            if (add) {
                a[r] += _mm512_load_ps(z);
                b[r] += _mm512_load_ps(z + 16);
            }
            _mm512_store_ps(z, a[r]);
            _mm512_store_ps(z + 16, b[r]);
        }
    }
}
} // namespace packed

extern "C" void packed_attention(const H *q, const H *k, const H *v, H *out, H *scratch) {
    using namespace packed;
#pragma omp parallel for num_threads(packed::workers()) schedule(dynamic, 1)
    for (int head = 0; head < 16; head++) {
        H *kp = scratch + pad * omp_get_thread_num();
        H *vp = kp + T * D;
        H *query = vp + T * D;
        H *weight = query + B * D;
        float *scores = reinterpret_cast<float *>(weight + B * N);
        float *mix = scores + B * N;
        int first = head * D;
        pack(k + first, v + first, kp, vp);
        for (int row = 0; row < T; row += B) {
            for (int i = 0; i < B; i++)
                for (int j = 0; j < D; j += 32) {
                    I r = _mm512_loadu_si512(q + first + (row + i) * P + j);
                    _mm512_store_si512(query + i * D + j, _mm512_rol_epi32(r, 16));
                }
            alignas(64) float den[B], top[B];
            for (int i = 0; i < B; i++) {
                den[i] = 0;
                top[i] = -INFINITY;
            }
            for (int start = 0; start < T; start += N) {
                const int n = std::min(N, T - start);
                for (int j = 0; j < n; j += W)
                    product<128, false>(query, kp + (start + j) * D, scores + j, D, n);
                for (int i = 0; i < B; i++) {
                    float *p = scores + i * n;
                    F maxraw = broadcast(-INFINITY);
                    for (int j = 0; j < n; j += 16)
                        maxraw = _mm512_max_ps(maxraw, _mm512_load_ps(p + j));
                    float peak =
                        std::max(top[i], _mm512_reduce_max_ps(maxraw) * 0.08838834764831845f);
                    F ma = broadcast(peak);
                    F a = broadcast(0), b = broadcast(0);
                    for (int j = 0; j < n; j += 32) {
                        F x = expo(_mm512_load_ps(p + j) * broadcast(0.08838834764831845f) - ma);
                        F y =
                            expo(_mm512_load_ps(p + j + 16) * broadcast(0.08838834764831845f) - ma);
                        a += x;
                        b += y;
                        _mm512_store_si512(
                            weight + i * n + j,
                            _mm512_rol_epi32((__m512i)_mm512_cvtne2ps_pbh(y, x), 16));
                    }
                    float sum = _mm512_reduce_add_ps(a + b);
                    if (start) {
                        float r = std::exp(top[i] - peak);
                        den[i] = std::fma(r, den[i], sum);
                        for (int j = 0; j < D; j += 16) {
                            float *addr = mix + i * D + j;
                            _mm512_store_ps(addr, _mm512_load_ps(addr) * broadcast(r));
                        }
                    } else
                        den[i] = sum;
                    top[i] = peak;
                }
                // Match the reference partial sums: 192+192+128 or 128+128.
                for (int j = 0; j < D; j += W) {
                    const H *z = vp + j * T + start * W;
                    if (n == 512) {
                        if (start)
                            product<192, true>(weight, z, mix + j, n, D);
                        else
                            product<192, false>(weight, z, mix + j, n, D);
                        product<192, true>(weight + 192, z + 192 * W, mix + j, n, D);
                        product<128, true>(weight + 384, z + 384 * W, mix + j, n, D);
                    } else {
                        product<128, true>(weight, z, mix + j, n, D);
                        product<128, true>(weight + 128, z + 128 * W, mix + j, n, D);
                    }
                }
            }
            for (int i = 0; i < B; i++) {
                F inv = broadcast(1.f / den[i]);
                for (int j = 0; j < D; j += 16)
                    _mm256_storeu_si256(
                        (__m256i *)(out + first + (row + i) * P + j),
                        (__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(mix + i * D + j) * inv));
            }
        }
    }
}
