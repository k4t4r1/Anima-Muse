// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// 4 x 24 AVX2 FMA microkernel and 4 x 16 tail for 1024-column panels.
// The early-clobber operands are updated before the result pointer is read.
// Fixed Anima inference shapes. AVX2 + FMA3, no AVX-512, no BF16 instructions.
#include <algorithm>
#include <immintrin.h>
#include <cstdint>
using H = uint16_t;
using V = __m256;
inline V load8(const H *x) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)x)), 16));
}
inline void rounded(H *out, V v) {
    auto bits = _mm256_castps_si256(v);
    auto tie = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    bits = _mm256_add_epi32(bits, _mm256_add_epi32(tie, _mm256_set1_epi32(32767)));
    bits = _mm256_srli_epi32(bits, 16);
    _mm_storeu_si128((__m128i *)out, _mm_packus_epi32(_mm256_castsi256_si128(bits),
                                                      _mm256_extracti128_si256(bits, 1)));
}
inline void pack8(const H *src, int stride, float *dest) {
    // Transpose a group of 8 weight rows. Each BF16 pair is consumed high word first.
    V v[8], a[8], b[8];
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++)
        v[i] = load8(src + i * stride);
#pragma GCC unroll 4
    for (int i = 0; i < 8; i += 2) {
        a[i] = _mm256_unpacklo_ps(v[i], v[i + 1]);
        a[i + 1] = _mm256_unpackhi_ps(v[i], v[i + 1]);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
        b[i] = _mm256_shuffle_ps(a[i], a[i + 2], 0x44);
        b[i + 1] = _mm256_shuffle_ps(a[i], a[i + 2], 0xee);
        b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44);
        b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xee);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        _mm256_storeu_ps(dest + (i ^ 1) * 16, _mm256_permute2f128_ps(b[i], b[i + 4], 0x20));
        _mm256_storeu_ps(dest + ((i + 4) ^ 1) * 16, _mm256_permute2f128_ps(b[i], b[i + 4], 0x31));
    }
}

inline void dot6x16(const float *a, const float *b, int count, float *c, int pitch, int valid,
                    bool add) {
    V l[6], h[6];
#pragma GCC unroll 6
    for (int r = 0; r < 6; r++)
        l[r] = h[r] = _mm256_setzero_ps();
    for (int k = 0; k < count; k++, a += 6, b += 16) {
        V lo = _mm256_loadu_ps(b), hi = _mm256_loadu_ps(b + 8);
#pragma GCC unroll 6
        for (int r = 0; r < 6; r++) {
            V x = _mm256_broadcast_ss(a + r);
            l[r] = _mm256_fmadd_ps(x, lo, l[r]);
            h[r] = _mm256_fmadd_ps(x, hi, h[r]);
        }
    }
    for (int r = 0; r < valid; r++, c += pitch) {
        if (add) {
            l[r] += _mm256_loadu_ps(c);
            h[r] += _mm256_loadu_ps(c + 8);
        }
        _mm256_storeu_ps(c, l[r]);
        _mm256_storeu_ps(c + 8, h[r]);
    }
}
// Scratch space for 1794 x 1024, 1024 x 1024 and 1792 x 1024 FP32 values.
static void fallback_linear(const H *x, const H *w, H *y, float *buf, int M, int N, int K) {
    float *A = buf, *B = A + 1794 * 1024, *C = B + 1024 * 1024;
#pragma omp parallel num_threads(ANIMA_THREADS)
    {
        for (int col = 0; col < N; col += 1024) {
            const int W = std::min(N - col, 1024);
            for (int k0 = 0; k0 < K; k0 += 1024) {
                int L = std::min(K - k0, 1024);
#pragma omp for schedule(static) nowait
                for (int j = 0; j < W; j += 16) {
                    for (int d = 0; d < 16; d += 8) {
                        const H *base = w + (col + j + d) * K + k0;
                        int k = 0;
                        for (; k + 8 <= L; k += 8)
                            pack8(base + k, K, B + j * L + k * 16 + d);
                        for (; k < L; k++)
                            for (int u = 0; u < 8; u++)
                                B[j * L + 16 * k + d + u] = _mm_castsi128_ps(_mm_cvtsi32_si128(
                                    int(uint32_t(base[u * K + (k ^ 1)]) << 16)))[0];
                    }
                }
#pragma omp for schedule(static)
                for (int r = 0; r < M; r += 6) {
                    for (int k = 0; k < L; k++) {
#pragma GCC unroll 6
                        for (int i = 0; i < 6; i++) {
                            uint32_t word =
                                (r + i < M) ? uint32_t(x[(r + i) * K + k0 + (k ^ 1)]) << 16 : 0;
                            __builtin_memcpy(A + r * L + k * 6 + i, &word, 4);
                        }
                    }
                }
                const int nc = (W + 63) / 64;
#pragma omp for schedule(dynamic, 1)
                for (int job = 0; job < ((M + 95) / 96) * nc; job++) {
                    const int row = job / nc * 96, start = job % nc * 64;
                    for (int j = start; j < std::min(start + 64, W); j += 16)
                        for (int i = row; i < std::min(row + 96, M); i += 6)
                            dot6x16(A + i * L, B + j * L, L, C + i * W + j, W, std::min(6, M - i),
                                    k0 != 0);
                }
            }
#pragma omp for schedule(static)
            for (int r = 0; r < M; r++)
                for (int j = 0; j < W; j += 8)
                    rounded(y + r * N + col + j, _mm256_loadu_ps(C + r * W + j));
        }
    }
}

// RMSNorm and optional rotary positions. Preserve the BF16 boundary before rotation.
extern "C" void normalize(H *x, const H *weight, const float *cosine, const float *sine) {
#pragma omp parallel for schedule(static) num_threads(ANIMA_THREADS)
    for (int row = 0; row < ANIMA_ROWS * 16; row++) {
        H *base = x + row * 128;
        V acc[4] = {};
        for (int j = 0; j < 128; j += 32) {
            for (int h = 0; h < 4; h++) {
                V v = load8(base + j + h * 8);
                acc[h] += v * v;
            }
        }
        V parts = acc[0] + acc[1] + acc[2] + acc[3];
        float sum = 0;
        for (int h = 0; h < 8; h++)
            sum += parts[h];
        V inv = _mm256_set1_ps(1.f / __builtin_sqrtf(sum * (1.f / 128.f) + 1.e-6f));
        for (int j = 0; j < 128; j += 8)
            rounded(base + j, (load8(base + j) * inv) * load8(weight + j));
        if (cosine) {
            for (int j = 0; j < 64; j += 8) {
                int ofs = row / 16 * 64 + j;
                V a = load8(base + j), b = load8(base + j + 64);
                V c = _mm256_loadu_ps(cosine + ofs), s = _mm256_loadu_ps(sine + ofs);
                rounded(base + j, _mm256_fnmadd_ps(b, s, a * c));
                rounded(base + j + 64, _mm256_fmadd_ps(a, s, b * c));
            }
        }
    }
}

#ifndef TILE
#define TILE 256
#endif

static_assert(TILE >= 2 && TILE <= 1024 && TILE % 2 == 0 && 1024 % TILE == 0,
              "The assembly loop handles two terms per iteration.");
static_assert((1792 * 1024 + 2048 * 1024 + 1792 * 2048) * sizeof(float) <= 30 * 1024 * 1024);

namespace opt_4x24 {

template <int PSTRIDE>
static inline __attribute__((always_inline)) void pack8_b(const H *__restrict src, int stride,
                                                          float *__restrict dest) {
    V v[8], a[8], b[8];
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++)
        v[i] = load8(src + i * stride);
#pragma GCC unroll 4
    for (int i = 0; i < 8; i += 2) {
        a[i] = _mm256_unpacklo_ps(v[i], v[i + 1]);
        a[i + 1] = _mm256_unpackhi_ps(v[i], v[i + 1]);
    }
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
        b[i] = _mm256_shuffle_ps(a[i], a[i + 2], 0x44);
        b[i + 1] = _mm256_shuffle_ps(a[i], a[i + 2], 0xee);
        b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44);
        b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xee);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        _mm256_storeu_ps(dest + (i ^ 1) * PSTRIDE, _mm256_permute2f128_ps(b[i], b[i + 4], 0x20));
        _mm256_storeu_ps(dest + ((i + 4) ^ 1) * PSTRIDE,
                         _mm256_permute2f128_ps(b[i], b[i + 4], 0x31));
    }
}

static inline __attribute__((always_inline)) void pack_a4x8(const H *__restrict src, int stride,
                                                            float *__restrict dest) {
    V v0 = load8(src + 0 * stride);
    V v1 = load8(src + 1 * stride);
    V v2 = load8(src + 2 * stride);
    V v3 = load8(src + 3 * stride);
    V t0 = _mm256_unpacklo_ps(v0, v1);
    V t1 = _mm256_unpackhi_ps(v0, v1);
    V t2 = _mm256_unpacklo_ps(v2, v3);
    V t3 = _mm256_unpackhi_ps(v2, v3);

    V k04 = _mm256_shuffle_ps(t0, t2, 0x44);
    V k15 = _mm256_shuffle_ps(t0, t2, 0xee);
    V k26 = _mm256_shuffle_ps(t1, t3, 0x44);
    V k37 = _mm256_shuffle_ps(t1, t3, 0xee);

    _mm_store_ps(dest + 0 * 4, _mm256_castps256_ps128(k15));
    _mm_store_ps(dest + 1 * 4, _mm256_castps256_ps128(k04));
    _mm_store_ps(dest + 2 * 4, _mm256_castps256_ps128(k37));
    _mm_store_ps(dest + 3 * 4, _mm256_castps256_ps128(k26));
    _mm_store_ps(dest + 4 * 4, _mm256_extractf128_ps(k15, 1));
    _mm_store_ps(dest + 5 * 4, _mm256_extractf128_ps(k04, 1));
    _mm_store_ps(dest + 6 * 4, _mm256_extractf128_ps(k37, 1));
    _mm_store_ps(dest + 7 * 4, _mm256_extractf128_ps(k26, 1));
}

static inline __attribute__((always_inline)) void dot4x24_asm(const float *a, const float *b,
                                                              float *partial, int resume) {
    uint64_t cnt = TILE / 2;
    asm volatile("test %[resume], %[resume]\n\t"
                 "jnz 1f\n\t"
                 "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
                 "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
                 "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
                 "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
                 "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
                 "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
                 "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
                 "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
                 "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
                 "vxorps %%ymm13, %%ymm13, %%ymm13\n\t"
                 "vxorps %%ymm14, %%ymm14, %%ymm14\n\t"
                 "vxorps %%ymm15, %%ymm15, %%ymm15\n\t"
                 "jmp 2f\n\t"
                 "1:\n\t"
                 "vmovaps 0(%[p]), %%ymm4\n\t"
                 "vmovaps 32(%[p]), %%ymm5\n\t"
                 "vmovaps 64(%[p]), %%ymm6\n\t"
                 "vmovaps 96(%[p]), %%ymm7\n\t"
                 "vmovaps 128(%[p]), %%ymm8\n\t"
                 "vmovaps 160(%[p]), %%ymm9\n\t"
                 "vmovaps 192(%[p]), %%ymm10\n\t"
                 "vmovaps 224(%[p]), %%ymm11\n\t"
                 "vmovaps 256(%[p]), %%ymm12\n\t"
                 "vmovaps 288(%[p]), %%ymm13\n\t"
                 "vmovaps 320(%[p]), %%ymm14\n\t"
                 "vmovaps 352(%[p]), %%ymm15\n\t"
                 ".p2align 5\n\t"
                 "2:\n\t"
                 "vmovups 0(%[b]), %%ymm0\n\t"
                 "vmovups 32(%[b]), %%ymm1\n\t"
                 "vmovups 64(%[b]), %%ymm2\n\t"
                 "vbroadcastss 0(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm4\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm5\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm6\n\t"
                 "vbroadcastss 4(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm7\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm8\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm9\n\t"
                 "vbroadcastss 8(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm10\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm11\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm12\n\t"
                 "vbroadcastss 12(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm13\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm14\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm15\n\t"
                 "vmovups 96(%[b]), %%ymm0\n\t"
                 "vmovups 128(%[b]), %%ymm1\n\t"
                 "vmovups 160(%[b]), %%ymm2\n\t"
                 "vbroadcastss 16(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm4\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm5\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm6\n\t"
                 "vbroadcastss 20(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm7\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm8\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm9\n\t"
                 "vbroadcastss 24(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm10\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm11\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm12\n\t"
                 "vbroadcastss 28(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm13\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm14\n\t"
                 "vfmadd231ps %%ymm2, %%ymm3, %%ymm15\n\t"
                 "add $32, %[a]\n\t"
                 "add $192, %[b]\n\t"
                 "dec %[cnt]\n\t"
                 "jnz 2b\n\t"
                 "vmovaps %%ymm4, 0(%[p])\n\t"
                 "vmovaps %%ymm5, 32(%[p])\n\t"
                 "vmovaps %%ymm6, 64(%[p])\n\t"
                 "vmovaps %%ymm7, 96(%[p])\n\t"
                 "vmovaps %%ymm8, 128(%[p])\n\t"
                 "vmovaps %%ymm9, 160(%[p])\n\t"
                 "vmovaps %%ymm10, 192(%[p])\n\t"
                 "vmovaps %%ymm11, 224(%[p])\n\t"
                 "vmovaps %%ymm12, 256(%[p])\n\t"
                 "vmovaps %%ymm13, 288(%[p])\n\t"
                 "vmovaps %%ymm14, 320(%[p])\n\t"
                 "vmovaps %%ymm15, 352(%[p])\n\t"
                 : [a] "+&r"(a), [b] "+&r"(b), [cnt] "+&r"(cnt)
                 : [p] "r"(partial), [resume] "r"(resume)
                 : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
                   "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15", "memory", "cc");
}

static inline __attribute__((always_inline)) void dot4x16_asm(const float *a, const float *b,
                                                              float *partial, int resume) {
    uint64_t cnt = TILE / 2;
    asm volatile("test %[resume], %[resume]\n\t"
                 "jnz 1f\n\t"
                 "vxorps %%ymm4, %%ymm4, %%ymm4\n\t"
                 "vxorps %%ymm5, %%ymm5, %%ymm5\n\t"
                 "vxorps %%ymm6, %%ymm6, %%ymm6\n\t"
                 "vxorps %%ymm7, %%ymm7, %%ymm7\n\t"
                 "vxorps %%ymm8, %%ymm8, %%ymm8\n\t"
                 "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
                 "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
                 "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
                 "jmp 2f\n\t"
                 "1:\n\t"
                 "vmovaps 0(%[p]), %%ymm4\n\t"
                 "vmovaps 32(%[p]), %%ymm5\n\t"
                 "vmovaps 64(%[p]), %%ymm6\n\t"
                 "vmovaps 96(%[p]), %%ymm7\n\t"
                 "vmovaps 128(%[p]), %%ymm8\n\t"
                 "vmovaps 160(%[p]), %%ymm9\n\t"
                 "vmovaps 192(%[p]), %%ymm10\n\t"
                 "vmovaps 224(%[p]), %%ymm11\n\t"
                 ".p2align 5\n\t"
                 "2:\n\t"
                 "vmovaps 0(%[b]), %%ymm0\n\t"
                 "vmovaps 32(%[b]), %%ymm1\n\t"
                 "vbroadcastss 0(%[a]), %%ymm2\n\t"
                 "vbroadcastss 4(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm2, %%ymm4\n\t"
                 "vfmadd231ps %%ymm1, %%ymm2, %%ymm5\n\t"
                 "vbroadcastss 8(%[a]), %%ymm2\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm6\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm7\n\t"
                 "vbroadcastss 12(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm2, %%ymm8\n\t"
                 "vfmadd231ps %%ymm1, %%ymm2, %%ymm9\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm10\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm11\n\t"
                 "vmovaps 64(%[b]), %%ymm0\n\t"
                 "vmovaps 96(%[b]), %%ymm1\n\t"
                 "vbroadcastss 16(%[a]), %%ymm2\n\t"
                 "vbroadcastss 20(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm2, %%ymm4\n\t"
                 "vfmadd231ps %%ymm1, %%ymm2, %%ymm5\n\t"
                 "vbroadcastss 24(%[a]), %%ymm2\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm6\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm7\n\t"
                 "vbroadcastss 28(%[a]), %%ymm3\n\t"
                 "vfmadd231ps %%ymm0, %%ymm2, %%ymm8\n\t"
                 "vfmadd231ps %%ymm1, %%ymm2, %%ymm9\n\t"
                 "vfmadd231ps %%ymm0, %%ymm3, %%ymm10\n\t"
                 "vfmadd231ps %%ymm1, %%ymm3, %%ymm11\n\t"
                 "add $32, %[a]\n\t"
                 "add $128, %[b]\n\t"
                 "dec %[cnt]\n\t"
                 "jnz 2b\n\t"
                 "vmovaps %%ymm4, 0(%[p])\n\t"
                 "vmovaps %%ymm5, 32(%[p])\n\t"
                 "vmovaps %%ymm6, 64(%[p])\n\t"
                 "vmovaps %%ymm7, 96(%[p])\n\t"
                 "vmovaps %%ymm8, 128(%[p])\n\t"
                 "vmovaps %%ymm9, 160(%[p])\n\t"
                 "vmovaps %%ymm10, 192(%[p])\n\t"
                 "vmovaps %%ymm11, 224(%[p])\n\t"
                 : [a] "+&r"(a), [b] "+&r"(b), [cnt] "+&r"(cnt)
                 : [p] "r"(partial), [resume] "r"(resume)
                 : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
                   "ymm10", "ymm11", "memory", "cc");
}

static inline void pack_a_slice(const H *__restrict x, float *__restrict A, int M, int K, int k0,
                                int D) {
#pragma omp for schedule(static)
    for (int i = 0; i < M; i += 4) {
        float *dst = A + i * D;
        const H *src = x + i * K + k0;
        for (int k = 0; k < D; k += 8) {
            pack_a4x8(src + k, K, dst + k * 4);
        }
    }
}

static inline void pack_b_panels_nowait(const H *__restrict w, float *__restrict B, int offset,
                                        int K, int k0, int n_halves) {
    constexpr int D = 1024;
#pragma omp for schedule(static) nowait
    for (int idx = 0; idx < n_halves * 43; idx++) {
        int half = idx / 43;
        int p = idx % 43;
        float *Bh = B + half * 1024 * D;
        int off = offset + half * 1024;
        if (p < 42) {
            int j = p * 24;
            float *bp = Bh + j * D;
            for (int k = 0; k < D; k += 8) {
                const H *base = w + (off + j) * K + k0 + k;
                float *dst = bp + k * 24;
                pack8_b<24>(base, K, dst);
                pack8_b<24>(base + 8 * K, K, dst + 8);
                pack8_b<24>(base + 16 * K, K, dst + 16);
            }
        } else {
            int j = 42 * 24;
            float *bp = Bh + j * D;
            for (int k = 0; k < D; k += 8) {
                const H *base = w + (off + j) * K + k0 + k;
                float *dst = bp + k * 16;
                pack8_b<16>(base, K, dst);
                pack8_b<16>(base + 8 * K, K, dst + 8);
            }
        }
    }
}

static void linear_k_le_2048_in_omp(const H *__restrict w, H *__restrict y,
                                    const float *__restrict A_all, float *__restrict B, int M,
                                    int N, int K) {
    constexpr int D = 1024;
    constexpr int NC = 1024;
    constexpr int R = 64;
    constexpr int N_COL_JOBS = 15;
    const int n_k = K / D;
    const int n_row_jobs = (M + R - 1) / R;

    for (int offset = 0; offset < N; offset += NC) {
#pragma omp for schedule(static)
        for (int blk = 0; blk < n_k * 43; blk++) {
            int ki = blk / 43;
            int p = blk % 43;
            int k0 = ki * D;
            float *Bk = B + ki * NC * D;
            if (p < 42) {
                int j = p * 24;
                float *bp = Bk + j * D;
                for (int k = 0; k < D; k += 8) {
                    const H *base = w + (offset + j) * K + k0 + k;
                    float *dst = bp + k * 24;
                    pack8_b<24>(base, K, dst);
                    pack8_b<24>(base + 8 * K, K, dst + 8);
                    pack8_b<24>(base + 16 * K, K, dst + 16);
                }
            } else {
                int j = 42 * 24;
                float *bp = Bk + j * D;
                for (int k = 0; k < D; k += 8) {
                    const H *base = w + (offset + j) * K + k0 + k;
                    float *dst = bp + k * 16;
                    pack8_b<16>(base, K, dst);
                    pack8_b<16>(base + 8 * K, K, dst + 8);
                }
            }
        }

#pragma omp for schedule(dynamic, 1)
        for (int job = 0; job < n_row_jobs * N_COL_JOBS; job++) {
            int row = (job / N_COL_JOBS) * R;
            int cj = job % N_COL_JOBS;
            int nr = std::min(R, M - row);

            if (cj < 14) {
                int col = cj * 72;
                alignas(64) float acc[R * 72];
                alignas(64) float tmp[R * 72];
                for (int start = 0; start < D; start += TILE) {
                    for (int p = 0; p < 3; p++) {
                        const float *bp = B + (col + p * 24) * D + start * 24;
                        for (int i = 0; i < nr; i += 4)
                            dot4x24_asm(A_all + (row + i) * D + start * 4, bp,
                                        acc + p * R * 24 + i * 24, start > 0);
                    }
                }
                if (n_k == 1) {
                    for (int i = 0; i < nr; i++) {
                        H *yp = y + (row + i) * N + offset + col;
                        for (int p = 0; p < 3; p++) {
                            const float *sp = acc + p * R * 24 + i * 24;
                            rounded(yp + p * 24 + 0, _mm256_load_ps(sp + 0));
                            rounded(yp + p * 24 + 8, _mm256_load_ps(sp + 8));
                            rounded(yp + p * 24 + 16, _mm256_load_ps(sp + 16));
                        }
                    }
                } else {
                    const float *A1 = A_all + M * D;
                    const float *B1 = B + NC * D;
                    for (int start = 0; start < D; start += TILE) {
                        for (int p = 0; p < 3; p++) {
                            const float *bp = B1 + (col + p * 24) * D + start * 24;
                            for (int i = 0; i < nr; i += 4)
                                dot4x24_asm(A1 + (row + i) * D + start * 4, bp,
                                            tmp + p * R * 24 + i * 24, start > 0);
                        }
                    }
                    for (int i = 0; i < nr; i++) {
                        H *yp = y + (row + i) * N + offset + col;
                        for (int p = 0; p < 3; p++) {
                            const float *sp0 = acc + p * R * 24 + i * 24;
                            const float *sp1 = tmp + p * R * 24 + i * 24;
                            rounded(yp + p * 24 + 0, _mm256_add_ps(_mm256_load_ps(sp0 + 0),
                                                                   _mm256_load_ps(sp1 + 0)));
                            rounded(yp + p * 24 + 8, _mm256_add_ps(_mm256_load_ps(sp0 + 8),
                                                                   _mm256_load_ps(sp1 + 8)));
                            rounded(yp + p * 24 + 16, _mm256_add_ps(_mm256_load_ps(sp0 + 16),
                                                                    _mm256_load_ps(sp1 + 16)));
                        }
                    }
                }
            } else {
                int col = 1008;
                alignas(64) float acc[R * 16];
                alignas(64) float tmp[R * 16];
                for (int start = 0; start < D; start += TILE) {
                    const float *bp = B + col * D + start * 16;
                    for (int i = 0; i < nr; i += 4)
                        dot4x16_asm(A_all + (row + i) * D + start * 4, bp, acc + i * 16, start > 0);
                }
                if (n_k == 1) {
                    for (int i = 0; i < nr; i++) {
                        H *yp = y + (row + i) * N + offset + col;
                        const float *sp = acc + i * 16;
                        rounded(yp + 0, _mm256_load_ps(sp + 0));
                        rounded(yp + 8, _mm256_load_ps(sp + 8));
                    }
                } else {
                    const float *A1 = A_all + M * D;
                    const float *B1 = B + NC * D;
                    for (int start = 0; start < D; start += TILE) {
                        const float *bp = B1 + col * D + start * 16;
                        for (int i = 0; i < nr; i += 4)
                            dot4x16_asm(A1 + (row + i) * D + start * 4, bp, tmp + i * 16,
                                        start > 0);
                    }
                    for (int i = 0; i < nr; i++) {
                        H *yp = y + (row + i) * N + offset + col;
                        const float *sp0 = acc + i * 16;
                        const float *sp1 = tmp + i * 16;
                        rounded(yp + 0,
                                _mm256_add_ps(_mm256_load_ps(sp0 + 0), _mm256_load_ps(sp1 + 0)));
                        rounded(yp + 8,
                                _mm256_add_ps(_mm256_load_ps(sp0 + 8), _mm256_load_ps(sp1 + 8)));
                    }
                }
            }
        }
    }
}

} // namespace opt_4x24

extern "C" void linear(const H *x, const H *w, H *y, float *buf, int M, int N, int K) {
    using namespace opt_4x24;
    constexpr int D = 1024;
    static_assert(D % TILE == 0);
    // The portable fallback can handle odd row counts but still requires
    // at most 1792 rows, whole 16-column vectors, and complete BF16 pairs.
    if (M <= 0 || M > 1792 || N <= 0 || N > 8192 || N % 16 || K <= 0 || K > 8192 || K % 2)
        return;
    if (M % 4 || N % 1024 || K % 1024 || (K > 2048 && N % 2048) ||
        (reinterpret_cast<uintptr_t>(buf) & 31)) {
        fallback_linear(x, w, y, buf, M, N, K);
        return;
    }

    if (K <= 2048) {
        float *A_all = buf;
        float *B = A_all + M * K;
#pragma omp parallel num_threads(ANIMA_THREADS)
        {
            for (int k0 = 0; k0 < K; k0 += D) {
                pack_a_slice(x, A_all + (k0 / D) * M * D, M, K, k0, D);
            }
            linear_k_le_2048_in_omp(w, y, A_all, B, M, N, K);
        }
        return;
    }

    float *A = buf;
    float *B = A + M * D;
    float *C = B + 2048 * D;
    constexpr int R = 64;
    constexpr int N_COL_JOBS = 15;
    const int n_row_jobs = (M + R - 1) / R;

#pragma omp parallel num_threads(ANIMA_THREADS)
    {
        for (int offset = 0; offset < N; offset += 2048) {
            for (int k0 = 0; k0 < K; k0 += D) {
                pack_b_panels_nowait(w, B, offset, K, k0, 2);
                pack_a_slice(x, A, M, K, k0, D);

#pragma omp for schedule(dynamic, 1)
                for (int job = 0; job < n_row_jobs * (2 * N_COL_JOBS); job++) {
                    int row = (job / (2 * N_COL_JOBS)) * R;
                    int cj_all = job % (2 * N_COL_JOBS);
                    int half = cj_all / N_COL_JOBS;
                    int cj = cj_all % N_COL_JOBS;
                    int nr = std::min(R, M - row);
                    const float *Bh = B + half * 1024 * D;
                    int col_base = half * 1024;

                    if (cj < 14) {
                        int col = cj * 72;
                        alignas(64) float tmp[R * 72];
                        for (int start = 0; start < D; start += TILE) {
                            for (int p = 0; p < 3; p++) {
                                const float *bp = Bh + (col + p * 24) * D + start * 24;
                                for (int i = 0; i < nr; i += 4)
                                    dot4x24_asm(A + (row + i) * D + start * 4, bp,
                                                tmp + p * R * 24 + i * 24, start > 0);
                            }
                        }
                        for (int i = 0; i < nr; i++) {
                            float *cp = C + (row + i) * 2048 + col_base + col;
                            H *yp = y + (row + i) * N + offset + col_base + col;
                            for (int p = 0; p < 3; p++) {
                                const float *sp = tmp + p * R * 24 + i * 24;
                                V v0 = _mm256_load_ps(sp + 0);
                                V v1 = _mm256_load_ps(sp + 8);
                                V v2 = _mm256_load_ps(sp + 16);
                                if (k0) {
                                    v0 = _mm256_add_ps(v0, _mm256_load_ps(cp + p * 24 + 0));
                                    v1 = _mm256_add_ps(v1, _mm256_load_ps(cp + p * 24 + 8));
                                    v2 = _mm256_add_ps(v2, _mm256_load_ps(cp + p * 24 + 16));
                                }
                                if (k0 + D == K) {
                                    rounded(yp + p * 24 + 0, v0);
                                    rounded(yp + p * 24 + 8, v1);
                                    rounded(yp + p * 24 + 16, v2);
                                } else {
                                    _mm256_store_ps(cp + p * 24 + 0, v0);
                                    _mm256_store_ps(cp + p * 24 + 8, v1);
                                    _mm256_store_ps(cp + p * 24 + 16, v2);
                                }
                            }
                        }
                    } else {
                        int col = 1008;
                        alignas(64) float tmp[R * 16];
                        for (int start = 0; start < D; start += TILE) {
                            const float *bp = Bh + col * D + start * 16;
                            for (int i = 0; i < nr; i += 4)
                                dot4x16_asm(A + (row + i) * D + start * 4, bp, tmp + i * 16,
                                            start > 0);
                        }
                        for (int i = 0; i < nr; i++) {
                            float *cp = C + (row + i) * 2048 + col_base + col;
                            H *yp = y + (row + i) * N + offset + col_base + col;
                            const float *sp = tmp + i * 16;
                            V v0 = _mm256_load_ps(sp + 0);
                            V v1 = _mm256_load_ps(sp + 8);
                            if (k0) {
                                v0 = _mm256_add_ps(v0, _mm256_load_ps(cp + 0));
                                v1 = _mm256_add_ps(v1, _mm256_load_ps(cp + 8));
                            }
                            if (k0 + D == K) {
                                rounded(yp + 0, v0);
                                rounded(yp + 8, v1);
                            } else {
                                _mm256_store_ps(cp + 0, v0);
                                _mm256_store_ps(cp + 8, v1);
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" void joint(const H *x, const H *w0, const H *w1, const H *w2, H *y0, H *y1, H *y2,
                      float *buf, int M, int N, int K) {
    using namespace opt_4x24;
    constexpr int D = 1024;
    if (M <= 0 || M > 1792 || N <= 0 || N > 8192 || N % 16 || K <= 0 || K > 8192 || K % 2)
        return;
    if (M % 4 || N % 1024 || K % 1024 || K > 2048 || (reinterpret_cast<uintptr_t>(buf) & 31)) {
        linear(x, w0, y0, buf, M, N, K);
        linear(x, w1, y1, buf, M, N, K);
        linear(x, w2, y2, buf, M, N, K);
        return;
    }
    float *A_all = buf;
    float *B = A_all + M * K;
#pragma omp parallel num_threads(ANIMA_THREADS)
    {
        for (int k0 = 0; k0 < K; k0 += D) {
            pack_a_slice(x, A_all + (k0 / D) * M * D, M, K, k0, D);
        }
        linear_k_le_2048_in_omp(w0, y0, A_all, B, M, N, K);
        linear_k_le_2048_in_omp(w1, y1, A_all, B, M, N, K);
        linear_k_le_2048_in_omp(w2, y2, A_all, B, M, N, K);
    }
}
extern "C" int anima_rows() { return ANIMA_ROWS; }
