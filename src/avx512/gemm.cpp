// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// Fixed image projection K = 2048 or 8192. Keep the 1024-term reduction
// boundaries of the 2T reference, including its order for each BF16 pair.
#include "transpose.h"
#include <algorithm>
namespace image {
constexpr int KC = 1024;
constexpr int MR = 14, V = 2, Arows = MR, Bcols = V * 16;
constexpr int R = 112, C = 64;
static_assert(R % MR == 0 && 2048 % C == 0 && C % Bcols == 0);
// Each worker keeps 64 columns of packed weights and FP32 partial sums.
// A is shared and exactly M*K BF16 words, without padding or a tail.
inline int stripe_size() { return C * (KC + ANIMA_ROWS * 2); }
// At most 128 independent stripes (8192 / 64) in any projection.
inline int worker_count() { return std::min(ANIMA_THREADS, 8192 / C); }

extern "C" int anima_stripe_words() { return worker_count() * stripe_size(); }

inline __attribute__((always_inline)) void dotpanel(const U *__restrict a, const U *__restrict b,
                                                    float *__restrict tmp, U *__restrict y, int N,
                                                    bool first, bool last) {
    F accum[MR][V];
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < V; ++j)
            accum[i][j] = _mm512_setzero_ps();
#pragma GCC unroll 2
    for (int k = 0; k < KC; k += 2) {
        __m512bh w[V];
#pragma GCC unroll 4
        for (int j = 0; j < V; ++j)
            w[j] = (__m512bh)_mm512_load_si512(b + k * Bcols + j * 32);
#pragma GCC unroll 16
        for (int i = 0; i < MR; ++i) {
            int pair;
            memcpy(&pair, a + k * Arows + 2 * i, 4);
            auto u = (__m512bh)_mm512_set1_epi32(pair);
#pragma GCC unroll 4
            for (int j = 0; j < V; ++j)
                accum[i][j] = _mm512_dpbf16_ps(accum[i][j], u, w[j]);
        }
    }
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i) {
#pragma GCC unroll 4
        for (int j = 0; j < V; ++j) {
            float *p = tmp + i * Bcols + j * 16;
            if (!first)
                accum[i][j] = _mm512_add_ps(accum[i][j], _mm512_load_ps(p));
            if (!last)
                _mm512_store_ps(p, accum[i][j]);
        }
        if (last)
            _mm512_storeu_si512(y + i * N, (__m512i)_mm512_cvtne2ps_pbh(accum[i][1], accum[i][0]));
    }
}

// A BF16 input is a 16-bit index. Each int32 table entry contains
// the exact BF16 result of ATen gelu_ in its low half.
inline void apply_gelu(U *tile, const int *lut) {
    for (int i = 0; i < MR * Bcols; i += 16) {
        __m256i bits = _mm256_load_si256((const __m256i *)(tile + i));
        I val = _mm512_i32gather_epi32(_mm512_cvtepu16_epi32(bits), lut, 4);
        _mm256_store_si256((__m256i *)(tile + i), _mm512_cvtepi32_epi16(val));
    }
}

// Only one 14 x 32 tile is materialized in row order. Round to BF16
// before GELU, then write the final activation directly in K-panel order.
inline void finish_up(const U *a, const U *b, float *p, U *hidden, const int *lut) {
    alignas(64) U tile[MR * Bcols];
    dotpanel(a, b, p, tile, Bcols, false, true);
    apply_gelu(tile, lut);
    transpose16<MR, MR * 2>(tile, Bcols, hidden);
}

enum class Pass { Standard, Up, Down };
static_assert(8192 % KC == 0 && KC % C == 0 && C % Bcols == 0);

// A is common to all projections, B is packed in per-worker stripes.
// A stripe needs no cross-thread synchronization or shared output.
template <int Count, Pass kind = Pass::Standard, bool paired = false>
void streamed(const U *__restrict x, const U *const weights[], U *__restrict out, int N, int K,
              U *__restrict scratch, const int *lut = nullptr, const U *__restrict x2 = nullptr,
              U *__restrict out2 = nullptr, U *__restrict scratch2 = nullptr) {
    const int M = ANIMA_ROWS, stripe = stripe_size(), workers = worker_count();
    constexpr int A = MR, B = Bcols;
    constexpr bool down = kind == Pass::Down;
    // Two independent accumulators use one packed stripe of weights.
    // A CFG pair never shares partial sums or crosses a reduction boundary.
    constexpr int branches = paired ? 2 : 1;
    const U *packed[2] = {down ? x : scratch, down ? x2 : scratch2};
    U *dest[2] = {out, out2};
#pragma omp parallel num_threads(std::min(workers, Count *(N / C)))
    {
        U *b = scratch + (down ? 0 : M * K) + omp_get_thread_num() * stripe;
        float *sums[2] = {reinterpret_cast<float *>(b + C * KC), nullptr};
        if constexpr (paired)
            sums[1] = reinterpret_cast<float *>(scratch2 + (down ? 0 : M * K) +
                                                omp_get_thread_num() * stripe + C * KC);
        if constexpr (!down) {
#pragma omp for schedule(dynamic, 2)
            for (int i = 0; i < M; i += A)
                for (int k = 0; k < K; k += 32) {
                    const int offset = (k / KC) * M * KC + i * KC + (k % KC) * A;
                    transpose16<A, 2 * A>(x + i * K + k, K, scratch + offset);
                    if constexpr (paired)
                        transpose16<A, 2 * A>(x2 + i * K + k, K, scratch2 + offset);
                }
        }
#pragma omp for schedule(dynamic, 1)
        for (int job = 0; job < Count * (N / C); job++) {
            int pr = job / (N / C), off = job * C % N;
            const U *w = weights[pr] + off * K;
            for (int k = 0; k < K; k += KC) {
                // Stream one set of 16 source rows at a time. The destination
                // layout interleaves two of these groups for the dot kernel.
                for (int j = 0; j < C; j += 16)
                    for (int p = 0; p < KC; p += 32) {
                        U *z = b + (j / B) * B * KC + p * B + 2 * (j % B);
                        transpose16<16, 64>(w + j * K + k + p, K, z);
                    }
                for (int branch = 0; branch < branches; branch++) {
                    U *y = dest[branch] + pr * M * N + off;
                    for (int r = 0; r < M; r += R)
                        for (int j = 0; j < C; j += B)
                            for (int i = r; i < std::min(M, r + R); i += A) {
                                const U *ap = packed[branch] + k * M + i * KC;
                                const U *bp = b + j * KC;
                                float *tmp = sums[branch] + j * M + i * B;
                                if constexpr (kind == Pass::Up) {
                                    if (k == 0)
                                        dotpanel(ap, bp, tmp, nullptr, 0, true, false);
                                    else {
                                        const int col = off + j;
                                        U *h = dest[branch] + (col / KC) * M * KC + i * KC +
                                               (col % KC) * A;
                                        finish_up(ap, bp, tmp, h, lut);
                                    }
                                } else {
                                    dotpanel(ap, bp, tmp, y + i * N + j, N, k == 0, k + KC == K);
                                }
                            }
                }
            }
        }
    }
}
} // namespace image

extern "C" void single(const U *x, const U *w, U *out, int N, int K, U *buf) {
    if (!((K == 2048 && (N == 2048 || N == 8192)) || (K == 8192 && N == 2048)))
        return;
    const U *weights[1] = {w};
    image::streamed<1>(x, weights, out, N, K, buf);
}

extern "C" void joint(const U *x, const U *q, const U *k, const U *v, U *out, U *buf) {
    const U *weights[3] = {q, k, v};
    image::streamed<3>(x, weights, out, 2048, 2048, buf);
}

// Disjoint scratch in BF16 words: anima_stripe_words() plus M*2048 for up.
// Down consumes the packed input directly and needs only the worker stripes.
extern "C" void mlp_up(const U *x, const U *w, U *packed, U *scratch, const int *lut) {
    const U *weights[1] = {w};
    image::streamed<1, image::Pass::Up>(x, weights, packed, 8192, 2048, scratch, lut);
}
extern "C" void mlp_down(const U *packed, const U *w, U *y, U *scratch) {
    const U *weights[1] = {w};
    image::streamed<1, image::Pass::Down>(packed, weights, y, 2048, 8192, scratch);
}
extern "C" int anima_rows() { return ANIMA_ROWS; }

// Both arenas use the single-image layout. The two input and output
// pointers are distinct from their packing scratch regions.
extern "C" void cfg_up(const U *x, const U *x2, const U *w, U *y, U *y2, U *buf, U *buf2,
                       const int *lut) {
    const U *weights[1] = {w};
    image::streamed<1, image::Pass::Up, true>(x, weights, y, 8192, 2048, buf, lut, x2, y2, buf2);
}
extern "C" void cfg_down(const U *x, const U *x2, const U *w, U *y, U *y2, U *buf, U *buf2) {
    const U *weights[1] = {w};
    image::streamed<1, image::Pass::Down, true>(x, weights, y, 2048, 8192, buf, nullptr, x2, y2,
                                                buf2);
}
extern "C" void cfg_joint(const U *x, const U *x2, const U *q, const U *k, const U *v, U *y, U *y2,
                          U *buf, U *buf2) {
    const U *weights[3] = {q, k, v};
    image::streamed<3, image::Pass::Standard, true>(x, weights, y, 2048, 2048, buf, nullptr, x2, y2,
                                                    buf2);
}
extern "C" void cfg_single(const U *x, const U *x2, const U *w, U *y, U *y2, U *buf, U *buf2) {
    const U *weights[1] = {w};
    image::streamed<1, image::Pass::Standard, true>(x, weights, y, 2048, 2048, buf, nullptr, x2, y2,
                                                    buf2);
}
