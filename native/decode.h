// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// Latent scaling constants match Wan2.1. See THIRD_PARTY.md for attribution.
struct Decoder {
    Weights w;
    bool avx2;
    explicit Decoder(const Request &r) : w(r.vae, r), avx2(r.backend == "avx2") {}
    T conv(T x, string k) {
        T v = w[k + ".weight"], b = w[k + ".bias"];
        if (v.dim() == 5)
            v = v.select(2, -1);
        return convolution(x, v, b, avx2);
    }
    T activate(T x, string k, bool silu = true) {
        T gamma = w[k + ".gamma"];
        auto &table = act().silu;
        int c = x.size(1), n = x.size(2) * x.size(3);
        T y = empty_like(x);
        float scale = std::sqrt(double(c));

#pragma omp parallel for
        for (int start = 0; start < n; start += 128) {
            int count = min(128, n - start);
            float sum[128]{};
            // Channel reduction accumulates 16 elements per group and 16 groups per level.
            for (int a = 0; a < c; a += 256) {
                float group[128]{};
                for (int b = a; b < min(c, a + 256); b += 16) {
                    float partial[128]{};
                    for (int j = b; j < min(c, b + 16); j++)
                        for (int i = 0; i < count; i++) {
                            float v = fp(x.b()[j * n + start + i]);
                            partial[i] += v * v;
                        }
                    for (int i = 0; i < count; i++)
                        group[i] += partial[i];
                }
                for (int i = 0; i < count; i++)
                    sum[i] += group[i];
            }
            for (int i = 0; i < count; i++) {
                sum[i] = round_bf(max(std::sqrt(sum[i]), 1e-12f));
            }
            for (int j = 0; j < c; j++) {
                float g = gamma.get(j);
                for (int i = 0; i < count; i++) {
                    int off = j * n + start + i;
                    H a = bf(round_bf(round_bf(fp(x.b()[off]) / sum[i]) * scale) * g);
                    y.b()[off] = silu ? table[a] : a;
                }
            }
        }
        return y;
    }
    T block(T x, string p) {
        string k = p + "residual.";
        T y = conv(activate(x, k + "0"), k + "2");
        y = conv(activate(y, k + "3"), k + "6");
        if (w.table.count(p + "shortcut.weight"))
            x = conv(x, p + "shortcut");
        return y.add_(x);
    }
    T attention(T x) {
        string p = "decoder.middle.1.";
        T y = conv(activate(x, p + "norm", false), p + "to_qkv");
        int c = x.size(1), n = x.size(2) * x.size(3);
        auto transform = [&](T z, int rows, int cols, Shape shape) {
            T t(shape);
#pragma omp parallel for
            for (int i = 0; i < rows; i += 32)
                for (int j = 0; j < cols; j += 32)
                    for (int k = i; k < min(i + 32, rows); k++)
                        for (int l = j; l < min(j + 32, cols); l++)
                            t.b()[l * rows + k] = z.b()[k * cols + l];
            return t;
        };
        auto qkv = y.chunk(3, 1);
        for (auto &z : qkv)
            z = transform(z, c, n, {1, n, 1, c});
        y.reset();
        T o = attention_op(qkv[0], qkv[1], qkv[2]);
        y = transform(o, n, c, x.dims);
        return conv(y, p + "proj").add_(x);
    }
    static string key(int i) { return "decoder.upsamples." + to_string(i) + "."; }
    T up(T x, int i) {
        int c = x.size(1), h = x.size(2), width = x.size(3);
        T y({1, c, 2 * h, 2 * width});
#pragma omp parallel for
        for (int j = 0; j < c * h; j++)
            for (int l = 0; l < width; l++) {
                auto p = y.b() + j * 4 * width + 2 * l;
                p[0] = p[1] = p[width * 2] = p[width * 2 + 1] = x.b()[j * width + l];
            }
        return conv(y, key(i) + "resample.1");
    }
    // Four input rows of halo cover all convolutions including the RGB head.
    T band(T x, int i, int n) {
        int h = x.size(2), width = x.size(3);
        T out = T({1, i == 11 ? 3 : x.size(1) / 2, h * 2, width * 2}, BF);
        n = min(n, max(1, (n + 8) * (i == 7 ? 128 : 256) / width - 8));
        for (int a = 0; a < h; a += n) {
            int end = min(h, a + n), lo = max(0, a - 4), hi = min(h, end + 4);
            T y = up(x.slice(2, lo, hi).contiguous(), i);
            for (int j = i + 1; j < i + 4; j++)
                y = block(y, key(j));
            if (i == 11)
                y = conv(activate(y, "decoder.head.0"), "decoder.head.2");
            out.slice(2, a * 2, end * 2).copy_(y.slice(2, (a - lo) * 2, (end - lo) * 2));
        }
        w.release();
        return out;
    }
    T decode(T x) {
        const double mean[] = {-0.7571, -0.7089, -0.9113, 0.1075,  -0.1745, 0.9653,
                               -0.1517, 1.5508,  0.4134,  -0.0715, 0.5517,  -0.3632,
                               -0.1922, -0.9497, 0.2503,  -0.2921};
        const double st[] = {2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                             3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160};
        T a({1, 16, x.size(3), x.size(4)});
        int n = x.size(3) * x.size(4);
        for (int j = 0; j < 16; j++)
            for (int i = 0; i < n; i++)
                a.b()[j * n + i] = bf(x.f()[j * n + i] * float(st[j]) + float(mean[j]));
        x = a;
        x = conv(conv(x, "conv2"), "decoder.conv1");
        x = block(x, "decoder.middle.0.");
        x = attention(x);
        x = block(x, "decoder.middle.2.");
        w.release();
        for (int i = 0; i < 7; i++) {
            x = i == 3 ? up(x, i) : block(x, key(i));
            w.release();
        }
        x = band(x, 7, avx2 ? 24 : 40);
        return band(x, 11, avx2 ? 12 : 24).to(FP);
    }
};
