// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "tensor.h"
#include <array>
#include <bit>
#include <cmath>
#include <dlfcn.h>
#include <limits>
#include <link.h>

extern "C" int MKL_CBWR_Get(int);
extern "C" int MKL_CBWR_Get_Auto_Branch();

namespace sampling {
// The reference CPU's FP32 sqrt is not always the correctly rounded sqrt.
// Start with its reciprocal-root estimates for [1,4), then refine both
// estimates in FP32. Do not contract these operations into FMAs.
inline float sqrt32(float x) {
    static constexpr auto seeds = [] {
        constexpr uint32_t deltas[] = {
#include "rsqrt_seeds.inc"
        };
        static_assert(std::size(deltas) == 512);
        std::array<uint16_t, 8192> table{};
        unsigned seed = 8192;
        for (unsigned i = 0; i < table.size(); ++i) {
            seed -= (deltas[i / 16] >> (2 * (i % 16))) & 3u;
            table[i] = uint16_t(seed);
        }
        return table;
    }();
    if (!(x >= std::numeric_limits<float>::min() && std::isfinite(x)))
        return std::sqrt(x);
    uint32_t bits = std::bit_cast<uint32_t>(x);
    int exponent = int(bits >> 23) - 127;
    // Index by exponent parity and the top 12 fraction bits. The estimates
    // are in units of 2^-13; each factor of four halves the reciprocal root.
    unsigned index = ((bits - 0x3f800000u) >> 11) & 8191;
    float r = std::ldexp(float(seeds[index]), -13 - (exponent >> 1));
    float s = x * r;
    float error = 0.5f * (1.f - s * r);
    s += s * error;
    r += r * error;
    return s + (0.5f * r) * (x - s * s);
}

// oneMKL's compatible branch reproduces the reference log/exp rounding.
// CBWR is process-wide within an MKL instance. Isolate the sampler so
// that model inference and any calling application keep their own dispatch.
class FlowMath {
    using Unary = void (*)(int, const float *, float *);
    using SetBranch = int (*)(int);
    void *handle = nullptr;

public:
    Unary log = vsLn, exp = vsExp;
    FlowMath() {
        // In the pinned oneMKL, AMD's default VML already matches COMPATIBLE
        // for log/exp. Reuse it without mapping a second engine on these hosts.
        // MKL_CBWR_Get(MKL_CBWR_BRANCH) returns OFF if CBWR is unset.
        constexpr int branch = 1, off = 1, automatic = 2;
        int current = MKL_CBWR_Get(branch);
        if (__builtin_cpu_is("amd") && (current == off || current == automatic) &&
            MKL_CBWR_Get_Auto_Branch() == automatic)
            return;

        static const char anchor = 0;
        Dl_info info{};
        if (!dladdr(&anchor, &info) || !info.dli_fname)
            throw std::runtime_error("Cannot locate sampler engine");
        handle = dlmopen(LM_ID_NEWLM, info.dli_fname, RTLD_NOW | RTLD_LOCAL);
        if (!handle)
            throw std::runtime_error(string("Cannot isolate sampler math: ") + dlerror());
        auto set = reinterpret_cast<SetBranch>(dlsym(handle, "MKL_CBWR_Set"));
        log = reinterpret_cast<Unary>(dlsym(handle, "vsLn"));
        exp = reinterpret_cast<Unary>(dlsym(handle, "vsExp"));
        constexpr int compatible = 3; // MKL_CBWR_COMPATIBLE
        if (!set || !log || !exp || set(compatible) != 0) {
            dlclose(handle);
            throw std::runtime_error("Cannot initialize compatible sampler math");
        }
    }
    FlowMath(const FlowMath &) = delete;
    FlowMath &operator=(const FlowMath &) = delete;
    ~FlowMath() {
        if (handle)
            dlclose(handle);
    }
};
inline const FlowMath &flow_math() {
    static const FlowMath ops;
    return ops;
}
inline float exp32(float t) {
    float result;
    flow_math().exp(1, &t, &result);
    return result;
}
inline float log32(float t) {
    float result;
    flow_math().log(1, &t, &result);
    return result;
}
} // namespace sampling
