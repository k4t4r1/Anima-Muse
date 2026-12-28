// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "flow_noise.h"
#include "flow_schedule.h"

namespace sampling {
extern "C" __m256 Sleef_expm1f8_u10avx2(__m256);
inline float loss(float t) { return -Sleef_expm1f8_u10avx2(_mm256_set1_ps(-t))[0]; }

// Preserve the operation boundaries of an FP32 tensor program, including
// re-deriving the slope from the predicted clean sample for Heun.
template <class Predict>
void flow_advance(T &x, T &history, Sampler method, const vector<float> &s, int i,
                  Predict &&predict, FlowNoise &random) {
    float a = s[i], b = s[i + 1];
    int64_t n = x.numel();
    T clean = predict(x, a);
    if (method == Sampler::Euler || method == Sampler::Heun) {
        float step = b - a;
        for (int64_t j = 0; j < n; ++j)
            clean.f()[j] = (x.f()[j] - clean.f()[j]) / a;
        if (method == Sampler::Heun && b > 0) {
            T probe(x.dims, FP);
            for (int64_t j = 0; j < n; ++j)
                probe.f()[j] = x.f()[j] + clean.f()[j] * step;
            T end = predict(probe, b);
            for (int64_t j = 0; j < n; ++j)
                clean.f()[j] = (clean.f()[j] + (probe.f()[j] - end.f()[j]) / b) * .5f;
        }
        for (int64_t j = 0; j < n; ++j)
            x.f()[j] += clean.f()[j] * step;
        return;
    }
    if (b == 0) {
        x = std::move(clean);
        return;
    }
    if (method == Sampler::EulerAncestral) {
        float down = b * (1.f + (b / a - 1.f));
        float signal = 1.f - b, remaining = 1.f - down;
        float deviation = sqrt32(b * b - down * down * (signal * signal) / (remaining * remaining));
        float ratio = down / a;
        T noise = gaussian(random.ancestral, n);
        for (int64_t j = 0; j < n; ++j) {
            float drift = ratio * x.f()[j] + (1.f - ratio) * clean.f()[j];
            x.f()[j] = (signal / remaining) * drift + noise.f()[j] * deviation;
        }
        return;
    }
    if (method == Sampler::Dpm2M) {
        float now = -log32(a), next = -log32(b), h = next - now;
        float retain = exp32(-next) / exp32(-now), gain = loss(h);
        float weight = i ? 1.f / (2.f * ((now + log32(s[i - 1])) / h)) : 0;
        for (int64_t j = 0; j < n; ++j) {
            float estimate = clean.f()[j];
            if (i)
                estimate = (1.f + weight) * estimate - weight * history.f()[j];
            x.f()[j] = retain * x.f()[j] + gain * estimate;
        }
    } else {
        auto snr = [](float t) { return -log32(t / (1.f - t)); };
        float now = snr(a), next = snr(b), h = next - now;
        float alpha = b * exp32(next), gain = loss(2.f * h);
        float correction = i ? .5f * alpha * gain * (1.f / ((now - snr(s[i - 1])) / h)) : 0;
        float decay = exp32(-h), deviation = sqrt32(gain);
        float minimum = s.back() > 0 ? s.back() : s[s.size() - 2];
        T noise = random.brownian(minimum, a, b);
        for (int64_t j = 0; j < n; ++j) {
            float y = b / a * decay * x.f()[j] + alpha * gain * clean.f()[j];
            if (i)
                y += correction * (clean.f()[j] - history.f()[j]);
            x.f()[j] = y + noise.f()[j] * b * deviation;
        }
    }
    history = std::move(clean);
}
} // namespace sampling
