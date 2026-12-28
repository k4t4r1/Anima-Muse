// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// W8A7 uses unsigned activation codes 1..127. Each adjacent pair
// fits in signed int16 before widening to int32 (2 * 127 * 127 = 32258).
#include <cstdint>
#include <immintrin.h>
using H = uint16_t;
static_assert(1792 * 8192 + 256 * 8192 + 32768 < 30 * 1024 * 1024);
namespace fast_avx2 {

static inline void quantize_pack_a_w8a7(const H *__restrict x, uint8_t *__restrict a_packed,
                                        float *__restrict sx, int M, int K) {
    const int K4 = K / 4;
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v63 = _mm256_set1_ps(63.0f), vn63 = _mm256_set1_ps(-63.0f);
    const __m256i v64 = _mm256_set1_epi32(64);
#pragma omp for schedule(static)
    for (int m0 = 0; m0 < M; m0 += 4) {
        int mr = (m0 + 4 <= M) ? 4 : (M - m0);
        uint32_t *dst = reinterpret_cast<uint32_t *>(a_packed + size_t(m0 / 4) * K4 * 16);
        float inv_s[4] = {0, 0, 0, 0};
        for (int r = 0; r < mr; r++) {
            const H *row = x + size_t(m0 + r) * K;
            __m256 vmax = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + k))), 16));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, sign_mask));
            }
            __m128 hi = _mm256_extractf128_ps(vmax, 1);
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float amax = _mm_cvtss_f32(m4);
            sx[m0 + r] = amax * (1.0f / 63.0f);
            inv_s[r] = (amax > 1e-12f) ? (63.0f / amax) : 0.0f;
        }
        for (int r = 0; r < mr; r++) {
            const H *row = x + size_t(m0 + r) * K;
            __m256 vis = _mm256_set1_ps(inv_s[r]);
            for (int k = 0; k < K; k += 8) {
                __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + k))), 16));
                __m256 qf = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vis), vn63), v63);
                __m256i qi = _mm256_add_epi32(_mm256_cvtps_epi32(qf), v64);
                __m128i lo = _mm256_castsi256_si128(qi), hi = _mm256_extracti128_si256(qi, 1);
                __m128i p8 = _mm_packus_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128());
                uint64_t q8 = uint64_t(_mm_cvtsi128_si64(p8));
                int k4 = k >> 2;
                dst[(k4 + 0) * 4 + r] = uint32_t(q8 & 0xFFFFFFFFu);
                dst[(k4 + 1) * 4 + r] = uint32_t(q8 >> 32);
            }
        }
        for (int r = mr; r < 4; r++) {
            for (int k4 = 0; k4 < K4; k4++)
                dst[k4 * 4 + r] = 0x40404040u;
        }
    }
}

static inline void quantize_pack_b_w8a7(const H *__restrict w, int8_t *__restrict b_packed,
                                        float *__restrict sw, int32_t *__restrict w_bias, int NC,
                                        int K) {
    const int K4 = K / 4;
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v127 = _mm256_set1_ps(127.0f), vn127 = _mm256_set1_ps(-127.0f);
#pragma omp for schedule(static)
    for (int c0 = 0; c0 < NC; c0 += 16) {
        uint32_t *dst_panel = reinterpret_cast<uint32_t *>(b_packed + size_t(c0 / 16) * K4 * 64);
        for (int c = 0; c < 16; c++) {
            const H *row = w + size_t(c0 + c) * K;
            __m256 vmax = _mm256_setzero_ps();
            for (int k = 0; k < K; k += 8) {
                __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + k))), 16));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, sign_mask));
            }
            __m128 hi = _mm256_extractf128_ps(vmax, 1);
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float amax = _mm_cvtss_f32(m4);
            sw[c0 + c] = amax * (1.0f / 127.0f);
            float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            __m256 vis = _mm256_set1_ps(inv_s);
            __m256i vsum = _mm256_setzero_si256();
            for (int k = 0; k < K; k += 8) {
                __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + k))), 16));
                __m256 qf = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, vis), vn127), v127);
                __m256i qi = _mm256_cvtps_epi32(qf);
                vsum = _mm256_add_epi32(vsum, qi);
                __m128i lo = _mm256_castsi256_si128(qi), h1 = _mm256_extracti128_si256(qi, 1);
                __m128i p8 = _mm_packs_epi16(_mm_packs_epi32(lo, h1), _mm_setzero_si128());
                uint64_t q8 = uint64_t(_mm_cvtsi128_si64(p8));
                int k4 = k >> 2;
                dst_panel[(k4 + 0) * 16 + c] = uint32_t(q8 & 0xFFFFFFFFu);
                dst_panel[(k4 + 1) * 16 + c] = uint32_t(q8 >> 32);
            }
            __m128i s4 =
                _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            w_bias[c0 + c] = _mm_cvtsi128_si32(s4) * 64;
        }
    }
}

static inline void micro_avx2_int8_4x16(const uint8_t *__restrict ap, const int8_t *__restrict bp,
                                        const float *__restrict sx, const float *__restrict sw,
                                        const int32_t *__restrict w_bias, H *__restrict yp, int ldc,
                                        int K4) {
    alignas(32) int32_t acc[4 * 16];
    alignas(32) static const int16_t ones16[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const char *a_ptr = reinterpret_cast<const char *>(ap);
    const char *b_ptr = reinterpret_cast<const char *>(bp);
    int64_t cnt = K4;
    asm volatile("vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
                 "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
                 "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
                 "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
                 "vpxor %%ymm4, %%ymm4, %%ymm4\n\t"
                 "vpxor %%ymm5, %%ymm5, %%ymm5\n\t"
                 "vpxor %%ymm6, %%ymm6, %%ymm6\n\t"
                 "vpxor %%ymm7, %%ymm7, %%ymm7\n\t"
                 "vmovdqa (%[ones]), %%ymm10\n\t"
                 "1:\n\t"
                 "vmovdqu 0(%[b]), %%ymm8\n\t"
                 "vmovdqu 32(%[b]), %%ymm9\n\t"
                 "vpbroadcastd 0(%[a]), %%ymm11\n\t"
                 "vpmaddubsw %%ymm8, %%ymm11, %%ymm12\n\t"
                 "vpmaddubsw %%ymm9, %%ymm11, %%ymm13\n\t"
                 "vpmaddwd %%ymm10, %%ymm12, %%ymm12\n\t"
                 "vpmaddwd %%ymm10, %%ymm13, %%ymm13\n\t"
                 "vpaddd %%ymm12, %%ymm0, %%ymm0\n\t"
                 "vpaddd %%ymm13, %%ymm1, %%ymm1\n\t"
                 "vpbroadcastd 4(%[a]), %%ymm11\n\t"
                 "vpmaddubsw %%ymm8, %%ymm11, %%ymm12\n\t"
                 "vpmaddubsw %%ymm9, %%ymm11, %%ymm13\n\t"
                 "vpmaddwd %%ymm10, %%ymm12, %%ymm12\n\t"
                 "vpmaddwd %%ymm10, %%ymm13, %%ymm13\n\t"
                 "vpaddd %%ymm12, %%ymm2, %%ymm2\n\t"
                 "vpaddd %%ymm13, %%ymm3, %%ymm3\n\t"
                 "vpbroadcastd 8(%[a]), %%ymm11\n\t"
                 "vpmaddubsw %%ymm8, %%ymm11, %%ymm12\n\t"
                 "vpmaddubsw %%ymm9, %%ymm11, %%ymm13\n\t"
                 "vpmaddwd %%ymm10, %%ymm12, %%ymm12\n\t"
                 "vpmaddwd %%ymm10, %%ymm13, %%ymm13\n\t"
                 "vpaddd %%ymm12, %%ymm4, %%ymm4\n\t"
                 "vpaddd %%ymm13, %%ymm5, %%ymm5\n\t"
                 "vpbroadcastd 12(%[a]), %%ymm11\n\t"
                 "vpmaddubsw %%ymm8, %%ymm11, %%ymm12\n\t"
                 "vpmaddubsw %%ymm9, %%ymm11, %%ymm13\n\t"
                 "vpmaddwd %%ymm10, %%ymm12, %%ymm12\n\t"
                 "vpmaddwd %%ymm10, %%ymm13, %%ymm13\n\t"
                 "vpaddd %%ymm12, %%ymm6, %%ymm6\n\t"
                 "vpaddd %%ymm13, %%ymm7, %%ymm7\n\t"
                 "add $16, %[a]\n\t"
                 "add $64, %[b]\n\t"
                 "dec %[cnt]\n\t"
                 "jnz 1b\n\t"
                 "vmovdqa %%ymm0,   0(%[c])\n\t"
                 "vmovdqa %%ymm1,  32(%[c])\n\t"
                 "vmovdqa %%ymm2,  64(%[c])\n\t"
                 "vmovdqa %%ymm3,  96(%[c])\n\t"
                 "vmovdqa %%ymm4, 128(%[c])\n\t"
                 "vmovdqa %%ymm5, 160(%[c])\n\t"
                 "vmovdqa %%ymm6, 192(%[c])\n\t"
                 "vmovdqa %%ymm7, 224(%[c])\n\t"
                 : [a] "+&r"(a_ptr), [b] "+&r"(b_ptr), [cnt] "+&r"(cnt)
                 : [c] "r"(acc), [ones] "r"(ones16)
                 : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
                   "ymm10", "ymm11", "ymm12", "ymm13", "cc", "memory");
    __m256i b0 = _mm256_loadu_si256((const __m256i *)(w_bias + 0));
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(w_bias + 8));
    __m256 sw0 = _mm256_loadu_ps(sw + 0), sw1 = _mm256_loadu_ps(sw + 8);
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF), v1 = _mm256_set1_epi32(1);
    const __m256i shuf =
        _mm256_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 6, 7, 10,
                         11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    for (int r = 0; r < 4; r++) {
        __m256 vsx = _mm256_set1_ps(sx[r]);
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(
                                      _mm256_load_si256((const __m256i *)(acc + r * 16 + 0)), b0)),
                                  _mm256_mul_ps(vsx, sw0));
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(
                                      _mm256_load_si256((const __m256i *)(acc + r * 16 + 8)), b1)),
                                  _mm256_mul_ps(vsx, sw1));
        auto store_bf8 = [&](__m256 f, H *dst) {
            __m256i bits = _mm256_castps_si256(f);
            bits = _mm256_add_epi32(
                bits, _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(bits, 16), v1), v7fff));
            __m256i s = _mm256_shuffle_epi8(bits, shuf);
            _mm_storeu_si128((__m128i *)dst, _mm_unpacklo_epi64(_mm256_castsi256_si128(s),
                                                                _mm256_extracti128_si256(s, 1)));
        };
        store_bf8(f0, yp + r * ldc + 0);
        store_bf8(f1, yp + r * ldc + 8);
    }
}

} // namespace fast_avx2

static inline void run_w8a7_proj_in_omp(const H *w, H *y, const uint8_t *a_buf, const float *sx,
                                        int8_t *b_buf, float *sw, int32_t *w_bias, int M, int N,
                                        int K, int NC) {
    const int K4 = K / 4;
    const int n_a_panels = M / 4;
    for (int off = 0; off < N; off += NC) {
        fast_avx2::quantize_pack_b_w8a7(w + size_t(off) * K, b_buf, sw, w_bias, NC, K);
        const int n_col_blocks = NC / 16;
        const int total_jobs = n_a_panels * n_col_blocks;
#pragma omp for schedule(dynamic, 8)
        for (int job = 0; job < total_jobs; job++) {
            int jb = job / n_a_panels;
            int ib = job % n_a_panels;
            const uint8_t *ap = a_buf + size_t(ib) * K4 * 16;
            const int8_t *bp = b_buf + size_t(jb) * K4 * 64;
            H *yp = y + size_t(ib * 4) * N + off + jb * 16;
            fast_avx2::micro_avx2_int8_4x16(ap, bp, sx + ib * 4, sw + jb * 16, w_bias + jb * 16, yp,
                                            N, K4);
        }
    }
}

extern "C" void linear_w8a7(const H *x, const H *w, H *y, float *buf, int M, int N, int K) {
    if (M <= 0 || M > 1792 || M % 4 || N <= 0 || N > 8192 || K <= 0 || K > 8192 || K % 16 ||
        N % 256)
        return;
    const int K4 = K / 4;
    const int NC = (K <= 2048 && N % 512 == 0) ? 512 : 256;
    const int n_a_panels = M / 4;
    uint8_t *a_buf = reinterpret_cast<uint8_t *>(buf);
    size_t a_bytes = (size_t(n_a_panels) * K4 * 16 + 63) & ~size_t(63);
    float *sx = reinterpret_cast<float *>(a_buf + a_bytes);
    size_t sx_bytes = (size_t(M) * 4 + 63) & ~size_t(63);
    int8_t *b_buf = reinterpret_cast<int8_t *>(a_buf + a_bytes + sx_bytes);
    size_t b_bytes = (size_t(NC / 16) * K4 * 64 + 63) & ~size_t(63);
    float *sw = reinterpret_cast<float *>(b_buf + b_bytes);
    size_t sw_bytes = (size_t(NC) * 4 + 63) & ~size_t(63);
    int32_t *w_bias = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(sw) + sw_bytes);

#pragma omp parallel num_threads(ANIMA_THREADS)
    {
        fast_avx2::quantize_pack_a_w8a7(x, a_buf, sx, M, K);
        run_w8a7_proj_in_omp(w, y, a_buf, sx, b_buf, sw, w_bias, M, N, K, NC);
    }
}

extern "C" void joint_w8a7(const H *x, const H *w0, const H *w1, const H *w2, H *y0, H *y1, H *y2,
                           float *buf, int M, int N, int K) {
    if (M <= 0 || M > 1792 || M % 4 || N <= 0 || N > 8192 || K <= 0 || K > 8192 || K % 16 ||
        N % 256)
        return;
    const int K4 = K / 4;
    const int NC = (K <= 2048 && N % 512 == 0) ? 512 : 256;
    const int n_a_panels = M / 4;
    uint8_t *a_buf = reinterpret_cast<uint8_t *>(buf);
    size_t a_bytes = (size_t(n_a_panels) * K4 * 16 + 63) & ~size_t(63);
    float *sx = reinterpret_cast<float *>(a_buf + a_bytes);
    size_t sx_bytes = (size_t(M) * 4 + 63) & ~size_t(63);
    int8_t *b_buf = reinterpret_cast<int8_t *>(a_buf + a_bytes + sx_bytes);
    size_t b_bytes = (size_t(NC / 16) * K4 * 64 + 63) & ~size_t(63);
    float *sw = reinterpret_cast<float *>(b_buf + b_bytes);
    size_t sw_bytes = (size_t(NC) * 4 + 63) & ~size_t(63);
    int32_t *w_bias = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(sw) + sw_bytes);

#pragma omp parallel num_threads(ANIMA_THREADS)
    {
        fast_avx2::quantize_pack_a_w8a7(x, a_buf, sx, M, K);
        run_w8a7_proj_in_omp(w0, y0, a_buf, sx, b_buf, sw, w_bias, M, N, K, NC);
        run_w8a7_proj_in_omp(w1, y1, a_buf, sx, b_buf, sw, w_bias, M, N, K, NC);
        run_w8a7_proj_in_omp(w2, y2, a_buf, sx, b_buf, sw, w_bias, M, N, K, NC);
    }
}
