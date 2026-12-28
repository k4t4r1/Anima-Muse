// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "solvers.h"

// The host controls noise scaling at the original first sigma. Only the
// internal SDE updates use the adjusted first time to avoid infinite log SNR.
extern "C" int anima_schedule(const char *method, const char *scheduler, int steps, double shift,
                              float *values, float *initial) try {
    if (!method || !scheduler || !values || steps < 1 || steps > 1000 ||
        !(shift > 0 && shift <= std::numeric_limits<float>::max()))
        return 0;
    auto s = sampling::flow_schedule(steps, shift, sampler_info(method).kind, scheduler, initial);
    std::copy(s.begin(), s.end(), values);
    return int(s.size());
} catch (...) {
    return 0;
}

// Optional host-model interface. Single batch, contiguous float32 CPU latent.
// A model prediction is x0, not the velocity. No foreign buffers are retained.
using FlowPredict = int (*)(const float *, float, float *);
extern "C" int anima_flow(const char *method, const char *scheduler, int steps, double shift,
                          uint64_t seed, float *data, int64_t count, FlowPredict predict) try {
    if (!data || !predict || count <= 0 || count > INT32_MAX || count % 16 ||
        steps < 1 || steps > 1000)
        return 0;
    vector<float> times(steps + 1);
    float initial;
    int length = anima_schedule(method, scheduler, steps, shift, times.data(), &initial);
    if (!length)
        return 0;
    times.resize(length);
    auto kind = sampler_info(method).kind;
    T x({count}, FP, data), history;
    sampling::FlowNoise random(seed, count, initial);
    auto clean = [&](const T &input, float t) {
        T out(input.dims, FP);
        require(predict(input.f(), t, out.f()) == 1, "Model prediction failed");
        return out;
    };
    for (int i = 0; i + 1 < length; ++i)
        sampling::flow_advance(x, history, kind, times, i, clean, random);
    if (x.f() != data)
        std::memcpy(data, x.f(), x.nbytes());
    return length - 1;
} catch (...) {
    return 0;
}
