// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
static bool wide;
#include <random>
#pragma GCC push_options
#pragma GCC optimize("fp-contract=fast")
#include "avx_mathfun.h"
T gaussian(std::mt19937 &rng, int64_t n) {
    T a({n}, FP);
    for (int64_t i = 0; i < n; i++)
        a.f()[i] = (rng() & 0xffffff) * (1.f / 16777216);
    for (int64_t i = 0; i < n; i += 16) {
        auto x = a.f() + i;
        auto radius = _mm256_sqrt_ps(
            _mm256_mul_ps(_mm256_set1_ps(-2), log256_ps(_mm256_set1_ps(1) - _mm256_load_ps(x))));
        __m256 s, c;
        sincos256_ps(_mm256_load_ps(x + 8) * _mm256_set1_ps(6.283185307179586f), &s, &c);
        _mm256_store_ps(x, radius * c);
        _mm256_store_ps(x + 8, radius * s);
    }
    return a;
}
T normal(uint64_t seed, int64_t n) {
    std::mt19937 rng(seed);
    return gaussian(rng, n);
}
#pragma GCC pop_options
// RMSNorm uses four independent eight-wide sums and a serial finish.
T rms(const T &a, const T &g) {
    T z = empty_like(a);
    int d = a.size(-1);
    int rows = a.numel() / d;
    require(g.numel() == d && d % 32 == 0 && a.is_contiguous(), "RMS shape mismatch");
#pragma omp parallel for if (rows >= 128)
    for (int r = 0; r < rows; r++) {
        float sums[32] = {};
        for (int k = 0; k < d; k += 512) {
            float vals[32] = {};
            for (int j = k; j < min(k + 512, d); j += 32)
                for (int i = 0; i < 32; i++) {
                    float x = a.get(r * d + j + i);
                    vals[i] += x * x;
                }
            for (int i = 0; i < 32; i++)
                sums[i] += vals[i];
        }
        float sum = 0;
        for (int i = 0; i < 8; i++)
            sum += sums[i] + sums[i + 8] + sums[i + 16] + sums[i + 24];
        float inv = 1.f / std::sqrt(sum / d + 1e-6f);
        for (int i = 0; i < d; i++)
            z.put(r * d + i, a.get(r * d + i) * inv * g.get(i));
    }
    return z;
}
// Welford moments with the same chunk and merge order as the CPU reference.
#pragma GCC push_options
#pragma GCC optimize("fp-contract=fast")
template <int L> struct Part {
    float m[L]{}, v[L]{};
    int count = 0;
    void merge(const Part &a) {
        float c = float(a.count) / (count + a.count);
        for (int j = 0; j < L; ++j) {
            float delta = a.m[j] - m[j], adj = delta * c;
            v[j] = std::fma(delta * count, adj, v[j] + a.v[j]);
            m[j] += adj;
        }
        count += a.count;
    }
};
template <int L> void layerrow(const H *x, H *y) {
    constexpr int chunks = 2048 / (32 * L);
    Part<L> stack[4];
    for (int i = 0; i < chunks; ++i) {
        for (int h = 0; h < 2; h++) {
            Part<L> t;
            t.count = 16;
            for (int j = 0; j < 16; ++j) {
                float inv = 1.f / (j + 1);
                for (int k = 0; k < L; k++) {
                    float v = fp(x[((i * 16 + j) * 2 + h) * L + k]), delta = v - t.m[k];
                    t.m[k] = std::fma(delta, inv, t.m[k]);
                    t.v[k] = std::fma(delta, v - t.m[k], t.v[k]);
                }
            }
            stack[0].merge(t);
        }
        for (int j = 1; j < std::countr_zero((unsigned)chunks) && !((i + 1) & ((1 << j) - 1));
             ++j) {
            stack[j].merge(stack[j - 1]);
            stack[j - 1] = {};
        }
    }
    auto &t = stack[0];
    for (int j = 1; j < 4; j++)
        if (stack[j].count)
            t.merge(stack[j]);
    float m = 0, v = 0;
    for (int i = 0; i < L; i++) {
        float c = 1.f / (i + 1), delta = t.m[i] - m;
        m += c * delta;
        v += t.v[i] + delta * delta * c * (i * t.count);
    }
    float scale = 1.f / std::sqrt(v / 2048 + 1e-6f), bias = -scale * m;
    for (int j = 0; j < 2048; j++)
        y[j] = bf(fp(x[j]) * scale + bias);
}
#pragma GCC pop_options
T layer(const T &x) {
    T z = empty_like(x);
    int rows = x.numel() / 2048;
#pragma omp parallel for
    for (int j = 0; j < rows; j++)
        layerrow<8>(x.b() + j * 2048, z.b() + j * 2048);
    return z;
}
T modnorm(const T &x, const vector<T> &m) {
    T y = layer(x);
    int rows = x.numel() / 2048;
#pragma omp parallel for
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < 2048; j++) {
            auto &v = y.b()[i * 2048 + j];
            v = bf(round_bf(fp(v) * round_bf(1 + fp(m[1].b()[j]))) + fp(m[0].b()[j]));
        }
    return y;
}
Pair angles(T a) {
    T c = empty_like(a), s = empty_like(a);
    vsCos(a.numel(), a.f(), c.f());
    vsSin(a.numel(), a.f(), s.f());
    return {c, s};
}
// Rounded 1/theta^(2*i/d), fixed by the three trained rotary embeddings.
T frequency(int dim) {
    T a({dim / 2}, FP);
    if (dim == 42) {
        constexpr float f[] = {
            0x1.0000000000000p+0f,  0x1.34196e0000000p-1f,  0x1.72cd340000000p-2f,
            0x1.be43b60000000p-3f,  0x1.0c8ae80000000p-3f,  0x1.4331cc0000000p-4f,
            0x1.84f8020000000p-5f,  0x1.d421080000000p-6f,  0x1.19b3200000000p-6f,
            0x1.53077e0000000p-7f,  0x1.9806b40000000p-8f,  0x1.eb10900000000p-9f,
            0x1.27805c0000000p-9f,  0x1.63a3ca0000000p-10f, 0x1.ac04640000000p-11f,
            0x1.018fe60000000p-11f, 0x1.35fab80000000p-12f, 0x1.7510720000000p-13f,
            0x1.c0fcda0000000p-14f, 0x1.0e2e6a0000000p-14f, 0x1.452aae0000000p-15f};
        std::memcpy(a.p, f, sizeof f);
        return a;
    }
    if (dim == 64) {
        constexpr float f[] = {
            0x1.0000000000000p+0f,  0x1.7ff2220000000p-1f,  0x1.1feb340000000p-1f,
            0x1.afd1360000000p-2f,  0x1.43d1360000000p-2f,  0x1.e5a8460000000p-3f,
            0x1.6c310e0000000p-3f,  0x1.111aee0000000p-3f,  0x1.99999a0000000p-4f,
            0x1.33281a0000000p-4f,  0x1.ccab840000000p-5f,  0x1.59742a0000000p-5f,
            0x1.030dc60000000p-5f,  0x1.84869e0000000p-6f,  0x1.235a720000000p-6f,
            0x1.b4f7e40000000p-7f,  0x1.47ae140000000p-7f,  0x1.eb73600000000p-8f,
            0x1.7089380000000p-8f,  0x1.145cee0000000p-8f,  0x1.9e7c700000000p-9f,
            0x1.36d21a0000000p-9f,  0x1.d22a500000000p-10f, 0x1.5d931c0000000p-10f,
            0x1.0624de0000000p-10f, 0x1.8929180000000p-11f, 0x1.26d42c0000000p-11f,
            0x1.ba2e4a0000000p-12f, 0x1.4b96c00000000p-12f, 0x1.f1502a0000000p-13f,
            0x1.74eea60000000p-13f, 0x1.17a8e40000000p-13f};
        std::memcpy(a.p, f, sizeof f);
        return a;
    }
    if (dim == 128) {
        constexpr float f[] = {
            0x1.0000000000000p+0f,  0x1.9c975a0000000p-1f,  0x1.4c7bc00000000p-1f,
            0x1.0bedde0000000p-1f,  0x1.afd1360000000p-2f,  0x1.5bf9fe0000000p-2f,
            0x1.186a080000000p-2f,  0x1.c3f06a0000000p-3f,  0x1.6c310e0000000p-3f,
            0x1.257b220000000p-3f,  0x1.d8ffac0000000p-4f,  0x1.7d298c0000000p-4f,
            0x1.33281a0000000p-4f,  0x1.ef0a260000000p-5f,  0x1.8eec7e0000000p-5f,
            0x1.41783a0000000p-5f,  0x1.030dc60000000p-5f,  0x1.a183500000000p-6f,
            0x1.5073160000000p-6f,  0x1.0f20100000000p-6f,  0x1.b4f7e40000000p-7f,
            0x1.6020a40000000p-7f,  0x1.1bc25a0000000p-7f,  0x1.c9548c0000000p-8f,
            0x1.7089380000000p-8f,  0x1.28fb5c0000000p-8f,  0x1.dea41c0000000p-9f,
            0x1.81b58a0000000p-9f,  0x1.36d21a0000000p-9f,  0x1.f4f1e00000000p-10f,
            0x1.93aeb80000000p-10f, 0x1.454dee0000000p-10f, 0x1.0624de0000000p-10f,
            0x1.a67e500000000p-11f, 0x1.5476880000000p-11f, 0x1.125c040000000p-11f,
            0x1.ba2e4a0000000p-12f, 0x1.6453f60000000p-12f, 0x1.1f24e40000000p-12f,
            0x1.cec9240000000p-13f, 0x1.74eea60000000p-13f, 0x1.2c86480000000p-13f,
            0x1.e459c40000000p-14f, 0x1.864f6a0000000p-14f, 0x1.3a87480000000p-14f,
            0x1.faeba80000000p-15f, 0x1.987f7c0000000p-15f, 0x1.492f560000000p-15f,
            0x1.0945640000000p-15f, 0x1.ab88820000000p-16f, 0x1.58863a0000000p-16f,
            0x1.15a1da0000000p-16f, 0x1.bf749e0000000p-17f, 0x1.68941c0000000p-17f,
            0x1.2291c60000000p-17f, 0x1.d44e640000000p-18f, 0x1.7961820000000p-18f,
            0x1.301c040000000p-18f, 0x1.ea20e00000000p-19f, 0x1.8af7560000000p-19f,
            0x1.3e47c80000000p-19f, 0x1.007bd80000000p-19f, 0x1.9d5ef20000000p-20f,
            0x1.4d1c980000000p-20f};
        std::memcpy(a.p, f, sizeof f);
        return a;
    }
    throw std::runtime_error("Unknown embedding");
}
Pair positions(int h, int w) {
    T a({1, h * w, 1, 64}, FP);
    auto freq = frequency(42);
    for (int i = 0; i < h * w; i++) {
        auto p = a.f() + i * 64;
        std::fill_n(p, 22, 0.f);
        for (int j = 0; j < 21; j++) {
            p[22 + j] = (i / w) * freq.f()[j];
            p[43 + j] = (i % w) * freq.f()[j];
        }
    }
    return angles(a);
}
Pair sequence(int n, int dim) {
    auto freq = frequency(dim);
    T a({n, dim / 2}, FP);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < dim / 2; j++)
            a.f()[i * (dim / 2) + j] = i * freq.f()[j];
    return angles(a);
}
extern "C" __m256 Sleef_expf8_u10avx2(__m256);
void silu_float(T x) {
    require(x.type == FP && x.numel() % 8 == 0, "Invalid SiLU input");
    int n = x.numel();
#pragma omp parallel for if (n >= 65536)
    for (int i = 0; i < n; i += 8) {
        auto v = _mm256_loadu_ps(x.f() + i);
        _mm256_storeu_ps(x.f() + i, v / (_mm256_set1_ps(1) + Sleef_expf8_u10avx2(-v)));
    }
}
#include "gelu.h"
struct Activations {
    std::array<int, 65536> gelu;
    std::array<H, 65536> silu;
    Activations() {
        T x({65536}, FP);
        for (int i = 0; i < 65536; i++) {
            float v = x.f()[i] = fp(i);
            gelu[i] = wide ? gelu_bf16[i] : gelu_avx2[i];
        }
        silu_float(x);
        for (int i = 0; i < 65536; i++)
            silu[i] = bf(x.f()[i]);
    }
};
const Activations &act() {
    static Activations table;
    return table;
}
void gelu_(T &x) {
    auto &lut = act().gelu;
    auto n = x.numel();
#pragma omp parallel for if (n >= 65536)
    for (int64_t i = 0; i < n; i++)
        x.b()[i] = lut[x.b()[i]];
}
T silu(T x) {
    auto &lut = act().silu;
    for (int i = 0; i < x.numel(); i++)
        x.b()[i] = lut[x.b()[i]];
    return x;
}
