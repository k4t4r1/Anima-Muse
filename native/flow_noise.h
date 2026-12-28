// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "tensor.h"
#include "flow_math.h"
#include <charconv>
#include <random>

namespace sampling {
// First 32-bit word of NumPy SeedSequence with a 24-word pool.
// A bridge's position in the dyadic tree supplies its two spawn coordinates.
inline uint32_t bridge_seed(uint64_t entropy, uint32_t path = 0, int depth = -1) {
    uint32_t pool[24];
    uint32_t factor = 0x43b0d7e5u;
    auto spread = [&](uint32_t v) {
        v ^= factor;
        factor *= 0x931e8875u;
        v *= factor;
        return v ^ (v >> 16);
    };
    auto stir = [](uint32_t &dst, uint32_t salt) {
        uint32_t x = 0xca01f9ddu * dst - 0x4973f715u * salt;
        dst = x ^ (x >> 16);
    };
    for (int i = 0; i < 24; ++i)
        pool[i] = spread(i == 0 ? uint32_t(entropy) : i == 1 ? uint32_t(entropy >> 32) : 0);
    for (auto &src : pool)
        for (auto &dst : pool)
            if (&src != &dst)
                stir(dst, spread(src));
    if (depth >= 0)
        for (uint32_t word : {path, uint32_t(depth)})
            for (auto &dst : pool)
                stir(dst, spread(word));
    constexpr uint32_t first = 0x8b51f9ddu;
    uint32_t x = (pool[0] ^ first) * (first * 0x58f38dedu);
    return x ^ (x >> 16);
}

// Same decimal rounding as round(t, 6), including binary half-way cases.
inline double tree_time(double t) {
    char buf[32];
    auto last = std::to_chars(buf, buf + sizeof buf, t, std::chars_format::fixed, 6);
    double rounded = 0;
    auto p = std::from_chars(buf, last.ptr, rounded);
    require(last.ec == std::errc{} && p.ec == std::errc{}, "Invalid Brownian time");
    return rounded;
}

// Reconstruct only the branches intersecting one interval. Replaying a node
// from its address keeps memory independent of the number of sampling steps.
struct FlowNoise {
    uint64_t seed;
    int64_t count;
    float top;
    std::mt19937 ancestral;
    FlowNoise(uint64_t seed, int64_t n, float top = 1.f)
        : seed(seed), count(n), top(top), ancestral(uint32_t(seed + 1)) {}

    void accumulate(T &sum, const T &w, double lo, double hi, double left, double right,
                    uint32_t path, int depth) const {
        if (left <= lo && hi <= right) {
            if (!sum.p)
                sum = w.clone();
            else
                for (int64_t j = 0; j < count; ++j)
                    sum.f()[j] += w.f()[j];
            return;
        }
        double mid = tree_time((lo + hi) * .5);
        require(lo < mid && mid < hi && depth < 24, "Invalid Brownian subdivision");
        double inv = 1. / (hi - lo), a = mid - lo, b = hi - mid;
        float scale = float(std::sqrt(a * b * inv));
        T z = normal(bridge_seed(seed, path, depth), count);
        for (int64_t j = 0; j < count; ++j)
            z.f()[j] = (float(a) * w.f()[j]) * float(inv) + scale * z.f()[j];
        if (left < mid)
            accumulate(sum, z, lo, mid, left, right, 2 * path, depth + 1);
        if (right > mid) {
            for (int64_t j = 0; j < count; ++j)
                z.f()[j] = w.f()[j] - z.f()[j];
            accumulate(sum, z, mid, hi, left, right, 2 * path + 1, depth + 1);
        }
    }
    T brownian(float bottom, float from, float to) const {
        double lo = tree_time(bottom), left = tree_time(to), right = tree_time(from);
        if (left == right)
            return zeros({count}, FP);
        T root = normal(bridge_seed(seed), count), sum;
        float scale = float(std::sqrt(double(top) - double(bottom)));
        for (int64_t j = 0; j < count; ++j)
            root.f()[j] *= scale;
        accumulate(sum, root, lo, tree_time(top), left, right, 0, 0);
        float divisor = sqrt32(from - to);
        for (int64_t j = 0; j < count; ++j)
            sum.f()[j] = -sum.f()[j] / divisor;
        return sum;
    }
};
} // namespace sampling
