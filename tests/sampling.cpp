// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the shipped engine. No weights, tokenizer, or Python required.
#include "../native/request.h"
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <zlib.h>

using Grid = int (*)(const char *, const char *, int, double, float *, float *);
using Predict = int (*)(const float *, float, float *);
using Solve = int (*)(const char *, const char *, int, double, uint64_t, float *, int64_t, Predict);
static int calls;
int predict(const float *x, float t, float *out) {
    ++calls;
    for (int i = 0; i < 64; ++i)
        out[i] = x[i] - (.125f * x[i] + .75f * t) * t;
    return 1;
}

// CRC32 over effective sigma array followed by the 64 FP32 outputs of
// ComfyUI 0.50.0 / torch 2.16.0+cpu, 4 steps, shift 3, seed 2026.
// Columns follow samplers[] in request.h. Inputs and velocity are shown here.
constexpr uint32_t expected[][5] = {
    {0x6a45d117u, 0xee42ba23u, 0xc38ff47eu, 0x20dbf907u, 0x6566ef16u},
    {0xe8a20318u, 0x6c79ef9au, 0x0f701320u, 0x80b606d7u, 0x851250d9u},
    {0xda907ad5u, 0x854a7421u, 0x101cc4b9u, 0xe07c1e72u, 0xc77d3354u},
    {0x990441c8u, 0x90670d10u, 0x848bcdd3u, 0xceeffcbau, 0xb66b0237u},
    {0xb7db16adu, 0x806f05e5u, 0x241b3dfdu, 0x837ec8ebu, 0xebc3951fu},
    {0xdfe23b28u, 0xccb42d28u, 0x555f6052u, 0x742b52acu, 0x47ad3e09u},
};
int main() try {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        puts("Skipping CPU tests: AVX2 and FMA required");
        return 0;
    }
    void *lib = dlopen("./bin/engine.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        throw std::runtime_error(dlerror());
    auto grid = reinterpret_cast<Grid>(dlsym(lib, "anima_schedule"));
    auto solve = reinterpret_cast<Solve>(dlsym(lib, "anima_flow"));
    require(grid && solve, "Missing sampler API");
    auto branch = reinterpret_cast<int (*)(int)>(dlsym(lib, "MKL_CBWR_Get"));
    require(branch != nullptr, "Missing oneMKL branch query");
    const int original_branch = branch(1);
    int mismatches = 0;
    float x[64], s[1001];
    require(!grid("euler", "other", 4, 3., s, nullptr) && !grid("euler", "simple", 1001, 3., s, nullptr),
            "Invalid schedule accepted");
    int row = 0;
    for (string name : {"simple", "normal", "sgm_uniform", "karras", "exponential", "beta"}) {
        int col = 0;
        for (auto &method : samplers) {
            for (int steps : {1, 2, 4, 8, 128, 1000}) {
                float initial;
                int n = grid(method.id, name.c_str(), steps, 3., s, &initial);
                require(initial == 1.f, "Invalid initial sigma");
                require(n > 1 && n <= steps + 1 && s[n - 1] == 0, "Invalid grid length");
                if (name != "beta" || steps < 128)
                    require(n == steps + 1, "Unexpected grid shortening");
                for (int i = 1; i < n; ++i)
                    require(s[i] < s[i - 1] && s[i - 1] <= 1, "Invalid sigma order");
                if (steps > 8)
                    continue;
                for (int j = 0; j < 64; ++j)
                    x[j] = j / 32.f - 1;
                calls = 0;
                int done = solve(method.id, name.c_str(), steps, 3., 2026, x, 64, predict);
                require(done == n - 1 && calls == (method.kind == Sampler::Heun ? 2*done-1 : done),
                        "Wrong number of updates or model evaluations");
                for (float v : x)
                    require(std::isfinite(v), "Non-finite latent");
                if (steps == 4) {
                    auto crc = crc32(0, reinterpret_cast<Bytef *>(s), n * sizeof(float));
                    crc = crc32(crc, reinterpret_cast<Bytef *>(x), sizeof x);
                    if (crc != expected[row][col]) {
                        ++mismatches;
                        fprintf(stderr, "ComfyUI mismatch: %s/%s CRC32=%08x expected=%08x\n",
                                name.c_str(), method.id, unsigned(crc), expected[row][col]);
                    }
                }
            }
            ++col;
        }
        ++row;
    }
    require(branch(1) == original_branch, "Sampler changed the model's oneMKL branch");
    require(!mismatches, std::to_string(mismatches) + " of 30 ComfyUI fixtures failed");
    puts("All 30 ComfyUI sampler/scheduler fixtures passed");
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
