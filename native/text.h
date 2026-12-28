// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
T rotate(T x, const Pair &cs) {
    int n = x.size(1), heads = x.size(2), d = x.size(3) / 2;
    for (int i = 0; i < n * heads; i++)
        for (int j = 0; j < d; j++) {
            int t = i / heads * d + j, u = i * 2 * d + j;
            float a = x.get(u), b = x.get(u + d), c = cs.first.f()[t], s = cs.second.f()[t];
            if (x.type == BF) {
                c = round_bf(c);
                s = round_bf(s);
                x.put(u, round_bf(a * c) - round_bf(b * s));
                x.put(u + d, round_bf(b * c) + round_bf(a * s));
            } else {
                x.put(u, std::fma(-b, s, a * c));
                x.put(u + d, std::fma(a, s, b * c));
            }
        }
    return x;
}
T text(const Request &r, const Input &input) {
    Weights w(r.encoder, r);
    T x = w.embed("embed_tokens.weight", input.q).to(FP);
    int n = x.size(1);
    Pair cs = sequence(n, 128);
    for (int i = 0; i < 28; i++) {
        string key = "layers." + to_string(i) + ".", att = key + "self_attn.";
        T y = w.rms(x, key + "input_layernorm");
        auto proj = [&](string name, int h) {
            return w.lin(y, att + name + "_proj").view({1, n, h, 128});
        };
        {
            T q = rotate(w.rms(proj("q", 16), att + "q_norm"), cs),
              k = rotate(w.rms(proj("k", 8), att + "k_norm"), cs), v = proj("v", 8);
            T o = attention_op(q, k, v, true, 8);

            x.add_(w.lin(o.view({1, n, -1}), att + "o_proj"));
        }
        y = w.rms(x, key + "post_attention_layernorm");
        for (int start = 0; start < n; start += 512) {
            auto part = y.slice(1, start, start + 512);
            T gate = w.lin(part, key + "mlp.gate_proj");
            silu_float(gate);

            T up = w.lin(part, key + "mlp.up_proj");
            for (int j = 0; j < gate.numel(); ++j)
                gate.f()[j] *= up.f()[j];
            x.slice(1, start, start + 512).add_(w.lin(gate, key + "mlp.down_proj"));
        }
        w.release();
    }
    return w.rms(x, "norm").to(BF);
}
T adapt(Weights &w, const T &ctx, const Shape &t5) {
    string p = "llm_adapter.";
    T x = w.embed(p + "embed.weight", t5);
    Pair rx = sequence(x.size(1), 64), rc = sequence(ctx.size(1), 64);
    for (int i = 0; i < 6; i++) {
        string key = p + "blocks." + to_string(i) + ".";
        for (string kind : {"self", "cross"}) {
            T h = w.rms(x, key + "norm_" + kind + "_attn"), kv = kind == "self" ? h : ctx;
            string att = key + kind + "_attn.";
            auto proj = [&](T z, string a) {
                return w.lin(z, att + a + "_proj").view({1, -1, 16, 64});
            };
            T q = rotate(w.rms(proj(h, "q"), att + "q_norm"), rx);
            T k = rotate(w.rms(proj(kv, "k"), att + "k_norm"), kind == "self" ? rx : rc);
            T o = attention_op(q, k, proj(kv, "v"));

            x.add_(w.lin(o.view(x.dims), att + "o_proj"));
        }
        T y = w.lin(w.rms(x, key + "norm_mlp"), key + "mlp.0");
        gelu_(y);
        x.add_(w.lin(y, key + "mlp.2"));
        w.release();
    }
    x = w.rms(w.lin(x, p + "out_proj"), p + "norm");
    w.release();
    if (x.size(1) >= 512)
        return x;
    T z = zeros({1, 512, x.size(2)});
    z.slice(1, 0, x.size(1)).copy_(x);
    return z;
}
