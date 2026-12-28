// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#include "solvers.h"

vector<T> dit(Projections &op, T noise, float sigma, const Pair &cs, vector<Branch *> branches) {
    auto &w = op.w;
    int h = noise.size(3), width = noise.size(4);
    T x = zeros({1, h * width / 4, 68});
    for (int c = 0; c < 16; c++)
        for (int j = 0; j < h; j++)
            for (int k = 0; k < width; k++)
                x.b()[((j / 2) * (width / 2) + k / 2) * 68 + c * 4 + (j % 2) * 2 + k % 2] =
                    noise.b()[(c * h + j) * width + k];
    x = w.lin(x, "x_embedder.proj.1");
    T phase({1024}, FP);
    for (int j = 0; j < 1024; j++)
        phase.f()[j] = float(-std::log(10000.)) * j / 1024;
    vsExp(1024, phase.f(), phase.f());
    for (int j = 0; j < 1024; j++)
        phase.f()[j] *= sigma;
    auto [co, si] = angles(phase);
    T emb({1, 1, 2048});
    for (int i = 0; i < 1024; i++) {
        emb.b()[i] = bf(co.f()[i]);
        emb.b()[1024 + i] = bf(si.f()[i]);
    }
    T z = w.lin(silu(w.lin(emb, "t_embedder.1.linear_1")), "t_embedder.1.linear_2");
    emb = silu(w.rms(emb, "t_embedding_norm"));
    w.release();
    auto mods = [&](string key) { return w.lin(w.lin(emb, key + ".1"), key + ".2"); };
    vector<T> states{x};
    for (int i = 0; i < 28; i++) {
        string p = "blocks." + to_string(i) + ".";
        vector<vector<T>> chunks;
        for (string a : {"self_attn", "cross_attn", "mlp"})
            chunks.push_back((mods(p + "adaln_modulation_" + a).add_(z)).chunk(3, -1));
        w.release();
        for (auto &state : states) {
            T y = op.self(modnorm(state, chunks[0]), p + "self_attn.", cs, i);
            state.addcmul_(chunks[0][2], y);
        }
        w.release();
        if (states.size() < branches.size())
            states.push_back(states[0].clone());
        for (size_t j = 0; j < branches.size(); ++j) {
            T y = op.cross(modnorm(states[j], chunks[1]), p + "cross_attn.", *branches[j], i);
            states[j].addcmul_(chunks[1][2], y);
        }
        w.release();
        op.mlp(states, chunks[2], p, i);
    }
    auto m = (mods("final_layer.adaln_modulation").add_(z.slice(2, 0, 4096))).chunk(2, -1);
    for (auto &state : states) {
        T out = w.lin(modnorm(state, m), "final_layer.linear");
        state = T({1, 16, 1, h, width}, FP);
        for (int c = 0; c < 16; c++)
            for (int j = 0; j < h; j++)
                for (int k = 0; k < width; k++)
                    state.f()[(c * h + j) * width + k] =
                        fp(out.b()[((j / 2) * (width / 2) + k / 2) * 64 +
                                   ((j % 2) * 2 + k % 2) * 16 + c]);
    }
    w.release();
    return states;
}

T denoise(const Request &r, const vector<float> &s) {
    int h = ((r.height + 15) / 16), width = ((r.width + 15) / 16);
    T a, b;
    if (r.cfg != 0)
        a = text(r, r.pos);
    if (r.cfg != 1)
        b = text(r, r.neg);
    malloc_trim(0);
    Weights w(r.model, r);
    Branch pos, neg;
    if (r.cfg != 0)
        pos = {adapt(w, a, r.pos.t5), int(r.pos.t5.size()), {}};
    if (r.cfg != 1)
        neg = {adapt(w, b, r.neg.t5), int(r.neg.t5.size()), {}};
    a.reset();
    b.reset();
    malloc_trim(0);
    T x = normal(r.seed, 64 * h * width).view({1, 16, 1, h * 2, width * 2});
    if (r.initial_sigma != 1.f)
        for (int64_t j = 0; j < x.numel(); ++j)
            x.f()[j] *= r.initial_sigma;
    auto cs = positions(h, width);
    Projections op(w, h * width);
    T history;
    auto predict = [&](const T &state, float sigma) {
        T noise = state.to(BF);
        auto denoised = [&](T v) {
            for (int64_t j = 0; j < v.numel(); ++j)
                v.f()[j] = state.f()[j] - v.f()[j] * sigma;
            return v;
        };
        if (r.cfg == 0 || r.cfg == 1)
            return denoised(dit(op, noise, sigma, cs, {r.cfg == 1 ? &pos : &neg})[0]);

        // ComfyUI combines the two denoised predictions after FP32 rounding.
        T n, p;
        if (r.shared && op.standard && op.wide && op.exact) {
            auto y = dit(op, noise, sigma, cs, {&neg, &pos});
            n = denoised(y[0]);
            p = denoised(y[1]);
        } else {
            n = denoised(dit(op, noise, sigma, cs, {&neg})[0]);
            p = denoised(dit(op, noise, sigma, cs, {&pos})[0]);
        }
        for (int64_t j = 0; j < n.numel(); ++j)
            n.f()[j] += (p.f()[j] - n.f()[j]) * float(r.cfg);
        return n;
    };
    sampling::FlowNoise random(r.seed, x.numel(), r.initial_sigma);
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        std::cerr << "Step " << (i + 1) << "/" << (s.size() - 1) << "\n";
        sampling::flow_advance(x, history, r.sampler, s, int(i), predict, random);
    }
    if (s.back() != 0.f)
        for (int64_t j = 0; j < x.numel(); ++j)
            x.f()[j] /= 1.f - s.back();
    return x;
}
