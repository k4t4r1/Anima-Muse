// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// W8A8 block projections for the AVX-512 BF16 + VNNI host only.
#include <cstdint>
#include <immintrin.h>
using U = uint16_t;
#ifndef __AVX512VNNI__
#error "fast modes require VNNI on the AVX-512 backend"
#endif
namespace fast_vnni {

static inline void quantize_pack_a(const U *__restrict x, uint8_t *__restrict a_packed,
                                   float *__restrict sx, int M, int K) {
    const int K4 = K / 4;
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v127 = _mm512_set1_ps(127.0f), vn127 = _mm512_set1_ps(-127.0f);
    const __m512i v128 = _mm512_set1_epi32(128);
#pragma omp for schedule(static)
    for (int m0 = 0; m0 < M; m0 += 6) {
        int mr = (m0 + 6 <= M) ? 6 : (M - m0);
        uint32_t *dst = reinterpret_cast<uint32_t *>(a_packed + size_t(m0 / 6) * K4 * 24);
        float inv_s[6] = {0, 0, 0, 0, 0, 0};
        for (int r = 0; r < mr; r++) {
            const U *row = x + size_t(m0 + r) * K;
            __m512 vmax = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(row + k))), 16));
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, sign_mask));
            }
            float amax = _mm512_reduce_max_ps(vmax);
            sx[m0 + r] = amax * (1.0f / 127.0f);
            inv_s[r] = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        }
        for (int r = 0; r < mr; r++) {
            const U *row = x + size_t(m0 + r) * K;
            __m512 vis = _mm512_set1_ps(inv_s[r]);
            for (int k = 0; k < K; k += 16) {
                __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(row + k))), 16));
                __m512 qf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vis), vn127), v127);
                __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), v128);
                __m128i qu8 = _mm512_cvtusepi32_epi8(qi);
                uint32_t q4[4];
                _mm_storeu_si128((__m128i *)q4, qu8);
                int k4 = k >> 2;
                dst[(k4 + 0) * 6 + r] = q4[0];
                dst[(k4 + 1) * 6 + r] = q4[1];
                dst[(k4 + 2) * 6 + r] = q4[2];
                dst[(k4 + 3) * 6 + r] = q4[3];
            }
        }
        for (int r = mr; r < 6; r++) {
            for (int k4 = 0; k4 < K4; k4++)
                dst[k4 * 6 + r] = 0x80808080u;
        }
    }
}

static inline void quantize_pack_b(const U *__restrict w, int8_t *__restrict b_packed,
                                   float *__restrict sw, int32_t *__restrict w_bias, int NC,
                                   int K) {
    const int K4 = K / 4;
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v127 = _mm512_set1_ps(127.0f), vn127 = _mm512_set1_ps(-127.0f);
#pragma omp for schedule(static)
    for (int c0 = 0; c0 < NC; c0 += 64) {
        uint32_t *dst_panel = reinterpret_cast<uint32_t *>(b_packed + size_t(c0 / 64) * K4 * 256);
        for (int c = 0; c < 64; c++) {
            const U *row = w + size_t(c0 + c) * K;
            __m512 vmax = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(row + k))), 16));
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, sign_mask));
            }
            float amax = _mm512_reduce_max_ps(vmax);
            sw[c0 + c] = amax * (1.0f / 127.0f);
            float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            __m512 vis = _mm512_set1_ps(inv_s);
            __m512i vsum = _mm512_setzero_si512();
            for (int k = 0; k < K; k += 16) {
                __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(row + k))), 16));
                __m512 qf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v, vis), vn127), v127);
                __m512i qi = _mm512_cvtps_epi32(qf);
                vsum = _mm512_add_epi32(vsum, qi);
                __m128i qs8 = _mm512_cvtsepi32_epi8(qi);
                uint32_t q4[4];
                _mm_storeu_si128((__m128i *)q4, qs8);
                int k4 = k >> 2;
                dst_panel[(k4 + 0) * 64 + c] = q4[0];
                dst_panel[(k4 + 1) * 64 + c] = q4[1];
                dst_panel[(k4 + 2) * 64 + c] = q4[2];
                dst_panel[(k4 + 3) * 64 + c] = q4[3];
            }
            w_bias[c0 + c] = _mm512_reduce_add_epi32(vsum) * 128;
        }
    }
}

template <int MR>
static inline void micro_6x64(const uint8_t *__restrict ap, const int8_t *__restrict bp,
                              const float *__restrict sx, const float *__restrict sw,
                              const int32_t *__restrict w_bias, U *__restrict yp, int ldc, int K4) {
    if constexpr (MR == 6) {
        alignas(64) int32_t acc[6 * 64];
        const char *a_ptr = reinterpret_cast<const char *>(ap);
        const char *b_ptr = reinterpret_cast<const char *>(bp);
        int64_t cnt = K4;
        asm volatile("vpxord %%zmm8,  %%zmm8,  %%zmm8\n\t"
                     "vpxord %%zmm9,  %%zmm9,  %%zmm9\n\t"
                     "vpxord %%zmm10, %%zmm10, %%zmm10\n\t"
                     "vpxord %%zmm11, %%zmm11, %%zmm11\n\t"
                     "vpxord %%zmm12, %%zmm12, %%zmm12\n\t"
                     "vpxord %%zmm13, %%zmm13, %%zmm13\n\t"
                     "vpxord %%zmm14, %%zmm14, %%zmm14\n\t"
                     "vpxord %%zmm15, %%zmm15, %%zmm15\n\t"
                     "vpxord %%zmm16, %%zmm16, %%zmm16\n\t"
                     "vpxord %%zmm17, %%zmm17, %%zmm17\n\t"
                     "vpxord %%zmm18, %%zmm18, %%zmm18\n\t"
                     "vpxord %%zmm19, %%zmm19, %%zmm19\n\t"
                     "vpxord %%zmm20, %%zmm20, %%zmm20\n\t"
                     "vpxord %%zmm21, %%zmm21, %%zmm21\n\t"
                     "vpxord %%zmm22, %%zmm22, %%zmm22\n\t"
                     "vpxord %%zmm23, %%zmm23, %%zmm23\n\t"
                     "vpxord %%zmm24, %%zmm24, %%zmm24\n\t"
                     "vpxord %%zmm25, %%zmm25, %%zmm25\n\t"
                     "vpxord %%zmm26, %%zmm26, %%zmm26\n\t"
                     "vpxord %%zmm27, %%zmm27, %%zmm27\n\t"
                     "vpxord %%zmm28, %%zmm28, %%zmm28\n\t"
                     "vpxord %%zmm29, %%zmm29, %%zmm29\n\t"
                     "vpxord %%zmm30, %%zmm30, %%zmm30\n\t"
                     "vpxord %%zmm31, %%zmm31, %%zmm31\n\t"
                     "vmovdqu64 0(%[b]), %%zmm0\n\t"
                     "vmovdqu64 64(%[b]), %%zmm1\n\t"
                     "vmovdqu64 128(%[b]), %%zmm2\n\t"
                     "vmovdqu64 192(%[b]), %%zmm3\n\t"
                     "1:\n\t"
                     "vpbroadcastd 0(%[a]), %%zmm4\n\t"
                     "vpbroadcastd 4(%[a]), %%zmm5\n\t"
                     "vpdpbusd %%zmm0, %%zmm4, %%zmm8\n\t"
                     "vpdpbusd %%zmm1, %%zmm4, %%zmm9\n\t"
                     "vpdpbusd %%zmm2, %%zmm4, %%zmm10\n\t"
                     "vpdpbusd %%zmm3, %%zmm4, %%zmm11\n\t"
                     "vpbroadcastd 8(%[a]), %%zmm4\n\t"
                     "vpdpbusd %%zmm0, %%zmm5, %%zmm12\n\t"
                     "vpdpbusd %%zmm1, %%zmm5, %%zmm13\n\t"
                     "vpdpbusd %%zmm2, %%zmm5, %%zmm14\n\t"
                     "vpdpbusd %%zmm3, %%zmm5, %%zmm15\n\t"
                     "vpbroadcastd 12(%[a]), %%zmm5\n\t"
                     "vpdpbusd %%zmm0, %%zmm4, %%zmm16\n\t"
                     "vpdpbusd %%zmm1, %%zmm4, %%zmm17\n\t"
                     "vpdpbusd %%zmm2, %%zmm4, %%zmm18\n\t"
                     "vpdpbusd %%zmm3, %%zmm4, %%zmm19\n\t"
                     "vpbroadcastd 16(%[a]), %%zmm4\n\t"
                     "vpdpbusd %%zmm0, %%zmm5, %%zmm20\n\t"
                     "vpdpbusd %%zmm1, %%zmm5, %%zmm21\n\t"
                     "vpdpbusd %%zmm2, %%zmm5, %%zmm22\n\t"
                     "vpdpbusd %%zmm3, %%zmm5, %%zmm23\n\t"
                     "vpbroadcastd 20(%[a]), %%zmm5\n\t"
                     "vpdpbusd %%zmm0, %%zmm4, %%zmm24\n\t"
                     "vpdpbusd %%zmm1, %%zmm4, %%zmm25\n\t"
                     "vpdpbusd %%zmm2, %%zmm4, %%zmm26\n\t"
                     "vpdpbusd %%zmm3, %%zmm4, %%zmm27\n\t"
                     "add $24, %[a]\n\t"
                     "add $256, %[b]\n\t"
                     "vpdpbusd %%zmm0, %%zmm5, %%zmm28\n\t"
                     "vpdpbusd %%zmm1, %%zmm5, %%zmm29\n\t"
                     "vpdpbusd %%zmm2, %%zmm5, %%zmm30\n\t"
                     "vpdpbusd %%zmm3, %%zmm5, %%zmm31\n\t"
                     "dec %[cnt]\n\t"
                     "jz 2f\n\t"
                     "vmovdqu64 0(%[b]), %%zmm0\n\t"
                     "vmovdqu64 64(%[b]), %%zmm1\n\t"
                     "vmovdqu64 128(%[b]), %%zmm2\n\t"
                     "vmovdqu64 192(%[b]), %%zmm3\n\t"
                     "jmp 1b\n\t"
                     "2:\n\t"
                     "vmovdqa64 %%zmm8,    0(%[c])\n\t"
                     "vmovdqa64 %%zmm9,   64(%[c])\n\t"
                     "vmovdqa64 %%zmm10, 128(%[c])\n\t"
                     "vmovdqa64 %%zmm11, 192(%[c])\n\t"
                     "vmovdqa64 %%zmm12, 256(%[c])\n\t"
                     "vmovdqa64 %%zmm13, 320(%[c])\n\t"
                     "vmovdqa64 %%zmm14, 384(%[c])\n\t"
                     "vmovdqa64 %%zmm15, 448(%[c])\n\t"
                     "vmovdqa64 %%zmm16, 512(%[c])\n\t"
                     "vmovdqa64 %%zmm17, 576(%[c])\n\t"
                     "vmovdqa64 %%zmm18, 640(%[c])\n\t"
                     "vmovdqa64 %%zmm19, 704(%[c])\n\t"
                     "vmovdqa64 %%zmm20, 768(%[c])\n\t"
                     "vmovdqa64 %%zmm21, 832(%[c])\n\t"
                     "vmovdqa64 %%zmm22, 896(%[c])\n\t"
                     "vmovdqa64 %%zmm23, 960(%[c])\n\t"
                     "vmovdqa64 %%zmm24,1024(%[c])\n\t"
                     "vmovdqa64 %%zmm25,1088(%[c])\n\t"
                     "vmovdqa64 %%zmm26,1152(%[c])\n\t"
                     "vmovdqa64 %%zmm27,1216(%[c])\n\t"
                     "vmovdqa64 %%zmm28,1280(%[c])\n\t"
                     "vmovdqa64 %%zmm29,1344(%[c])\n\t"
                     "vmovdqa64 %%zmm30,1408(%[c])\n\t"
                     "vmovdqa64 %%zmm31,1472(%[c])\n\t"
                     : [a] "+&r"(a_ptr), [b] "+&r"(b_ptr), [cnt] "+&r"(cnt)
                     : [c] "r"(acc)
                     : "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm8", "zmm9", "zmm10",
                       "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18",
                       "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26",
                       "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "cc", "memory");
        __m512i b0 = _mm512_loadu_si512(w_bias + 0), b1 = _mm512_loadu_si512(w_bias + 16);
        __m512i b2 = _mm512_loadu_si512(w_bias + 32), b3 = _mm512_loadu_si512(w_bias + 48);
        __m512 sw0 = _mm512_loadu_ps(sw + 0), sw1 = _mm512_loadu_ps(sw + 16);
        __m512 sw2 = _mm512_loadu_ps(sw + 32), sw3 = _mm512_loadu_ps(sw + 48);
        for (int r = 0; r < 6; r++) {
            __m512 vsx = _mm512_set1_ps(sx[r]);
            __m512 f0 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512(acc + r * 64 + 0), b0)),
                _mm512_mul_ps(vsx, sw0));
            __m512 f1 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512(acc + r * 64 + 16), b1)),
                _mm512_mul_ps(vsx, sw1));
            __m512 f2 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512(acc + r * 64 + 32), b2)),
                _mm512_mul_ps(vsx, sw2));
            __m512 f3 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512(acc + r * 64 + 48), b3)),
                _mm512_mul_ps(vsx, sw3));
            _mm512_storeu_si512(yp + r * ldc + 0, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
            _mm512_storeu_si512(yp + r * ldc + 32, (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
        }
    } else {
        __m512i c[4][4];
        for (int r = 0; r < 4; r++)
            for (int j = 0; j < 4; j++)
                c[r][j] = _mm512_setzero_si512();
        const uint32_t *a32 = reinterpret_cast<const uint32_t *>(ap);
        const __m512i *b512 = reinterpret_cast<const __m512i *>(bp);
        for (int k = 0; k < K4; k++) {
            __m512i bv0 = b512[0], bv1 = b512[1], bv2 = b512[2], bv3 = b512[3];
            for (int r = 0; r < 4; r++) {
                __m512i av = _mm512_set1_epi32(a32[r]);
                c[r][0] = _mm512_dpbusd_epi32(c[r][0], av, bv0);
                c[r][1] = _mm512_dpbusd_epi32(c[r][1], av, bv1);
                c[r][2] = _mm512_dpbusd_epi32(c[r][2], av, bv2);
                c[r][3] = _mm512_dpbusd_epi32(c[r][3], av, bv3);
            }
            a32 += 6;
            b512 += 4;
        }
        __m512i b0 = _mm512_loadu_si512(w_bias + 0), b1 = _mm512_loadu_si512(w_bias + 16);
        __m512i b2 = _mm512_loadu_si512(w_bias + 32), b3 = _mm512_loadu_si512(w_bias + 48);
        __m512 sw0 = _mm512_loadu_ps(sw + 0), sw1 = _mm512_loadu_ps(sw + 16);
        __m512 sw2 = _mm512_loadu_ps(sw + 32), sw3 = _mm512_loadu_ps(sw + 48);
        for (int r = 0; r < 4; r++) {
            __m512 vsx = _mm512_set1_ps(sx[r]);
            __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c[r][0], b0)),
                                      _mm512_mul_ps(vsx, sw0));
            __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c[r][1], b1)),
                                      _mm512_mul_ps(vsx, sw1));
            __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c[r][2], b2)),
                                      _mm512_mul_ps(vsx, sw2));
            __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(c[r][3], b3)),
                                      _mm512_mul_ps(vsx, sw3));
            _mm512_storeu_si512(yp + r * ldc + 0, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
            _mm512_storeu_si512(yp + r * ldc + 32, (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
        }
    }
}

template <int Projections>
static void project_vnni(const U *x, const U *const weights[], U *out, int N, int K, U *buf) {
    const int M = ANIMA_ROWS;

    static_assert(1794 * 2048 + 1024 * 2048 + 32768 < 16 * 1024 * 1024);
    static_assert(1794 * 8192 + 512 * 8192 + 32768 < 48 * 1024 * 1024);
    const int K4 = K / 4;
    const int NC = (K <= 2048) ? 1024 : 512;
    const int n_a_panels = (M + 5) / 6;
    uint8_t *a_buf = reinterpret_cast<uint8_t *>(buf);
    size_t a_bytes = (size_t(n_a_panels) * K4 * 24 + 63) & ~size_t(63);
    float *sx = reinterpret_cast<float *>(a_buf + a_bytes);
    size_t sx_bytes = (size_t(M) * 4 + 63) & ~size_t(63);
    int8_t *b_buf = reinterpret_cast<int8_t *>(a_buf + a_bytes + sx_bytes);
    size_t b_bytes = (size_t(NC / 64) * K4 * 256 + 63) & ~size_t(63);
    float *sw = reinterpret_cast<float *>(b_buf + b_bytes);
    size_t sw_bytes = (size_t(NC) * 4 + 63) & ~size_t(63);
    int32_t *w_bias = reinterpret_cast<int32_t *>(reinterpret_cast<uint8_t *>(sw) + sw_bytes);

#pragma omp parallel num_threads(ANIMA_THREADS)
    {
        quantize_pack_a(x, a_buf, sx, M, K);
        for (int p = 0; p < Projections; p++) {
            const U *wp = weights[p];
            U *yp_base = out + size_t(p) * M * N;
            for (int off = 0; off < N; off += NC) {
                quantize_pack_b(wp + size_t(off) * K, b_buf, sw, w_bias, NC, K);
                const int n_col_blocks = NC / 64;
                const int total_jobs = n_a_panels * n_col_blocks;
#pragma omp for schedule(dynamic, 4)
                for (int job = 0; job < total_jobs; job++) {
                    int jb = job / n_a_panels;
                    int ib = job % n_a_panels;
                    int m0 = ib * 6;
                    int c0 = jb * 64;
                    const uint8_t *ap = a_buf + size_t(ib) * K4 * 24;
                    const int8_t *bp = b_buf + size_t(jb) * K4 * 256;
                    U *yp = yp_base + size_t(m0) * N + off + c0;
                    if (m0 + 6 <= M)
                        micro_6x64<6>(ap, bp, sx + m0, sw + c0, w_bias + c0, yp, N, K4);
                    else
                        micro_6x64<4>(ap, bp, sx + m0, sw + c0, w_bias + c0, yp, N, K4);
                }
            }
        }
    }
}

} // namespace fast_vnni

extern "C" void single_vnni(const U *x, const U *w, U *out, int N, int K, U *buf) {
    if (!((K == 2048 && (N == 2048 || N == 8192)) || (K == 8192 && N == 2048)))
        return;
    const U *weights[1] = {w};
    fast_vnni::project_vnni<1>(x, weights, out, N, K, buf);
}

extern "C" void joint_vnni(const U *x, const U *q, const U *k, const U *v, U *out, U *buf) {
    const U *weights[3] = {q, k, v};
    fast_vnni::project_vnni<3>(x, weights, out, 2048, 2048, buf);
}
