// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "schedule.h"
#include "tensor.h"
#include "flow_math.h"
#include <immintrin.h>
extern "C" __m256 Sleef_powf8_u10avx2(__m256, __m256);

namespace sampling {
// CPU linspace counts inwards from both ends. Each product plus its
// endpoint is rounded once; the step itself was rounded to FP32 first.
inline float grid(float a, float b, int i, int count) {
    if (count == 1)
        return a;
    float step = (b - a) / (count - 1);
    return i < count / 2 ? std::fma(step, float(i), a)
                         : std::fma(-step, float(count - 1 - i), b);
}

inline vector<float> flow_schedule(int steps, double shift, Sampler method, const string &name,
                                   float *initial = nullptr) {
    auto flow = [shift](float t) {
        return (float(shift) * t) / (1.f + float(shift - 1.) * t);
    };
    float low = flow(.001f), high = flow(1.f);
    // ComfyUI counts a near-zero lower endpoint as the final time.
    bool terminal_low = name == "normal" && double(flow(low)) <= 1e-5;
    vector<float> s;
    s.reserve(steps + 1);
    if (name == "simple") {
        double stride = 1000. / steps;
        for (int i = 0; i < steps; ++i)
            s.push_back(flow((1000 - int(i * stride)) / 1000.f));
    } else if (name == "beta") {
        int last = -1;
        for (int i = 0; i < steps; ++i) {
            int index = beta_index(i, steps);
            if (index != last)
                s.push_back(flow((index + 1) / 1000.f));
            last = index;
        }
    } else if (name == "normal" || name == "sgm_uniform") {
        int count = steps + (name == "sgm_uniform" || terminal_low);
        for (int i = 0; i < steps; ++i)
            s.push_back(flow(grid(high, low, i, count)));
    } else if (name == "exponential") {
        float a = float(std::log(double(high))), b = float(std::log(double(low)));
        for (int i = 0; i < steps; ++i)
            s.push_back(grid(a, b, i, steps));
        flow_math().exp(steps, s.data(), s.data());
    } else if (name == "karras") {
        double start = std::pow(double(high), 1. / 7.);
        float delta = float(std::pow(double(low), 1. / 7.) - start);
        for (int i = 0; i < steps; ++i)
            s.push_back(float(start) + grid(0, 1, i, steps) * delta);
        s.resize((steps + 7) / 8 * 8, 1.f);
        for (size_t i = 0; i < s.size(); i += 8)
            _mm256_storeu_ps(s.data() + i, Sleef_powf8_u10avx2(
                _mm256_loadu_ps(s.data() + i), _mm256_set1_ps(7.f)));
        s.resize(steps);
    } else
        throw std::runtime_error("Unknown scheduler");
    if (initial)
        *initial = s.front();
    if (method == Sampler::Dpm2MSde && s.front() >= 1.f) {
        constexpr double t = 1. - 1e-4;
        s.front() = float(shift * t / (1 + (shift - 1) * t));
    }
    s.push_back(terminal_low ? flow(low) : 0.f);
    for (size_t i = 0; i + 1 < s.size(); ++i)
        require(s[i] > s[i + 1] && s[i] <= 1 && (method != Sampler::Dpm2MSde || s[i] < 1),
                "Strictly descending FP32 schedule required. Reduce steps or shift.");
    return s;
}
} // namespace sampling
