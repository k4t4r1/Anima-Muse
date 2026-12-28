// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.

// Exponential approximations and reduction order used by CPU flash attention.
inline float fast_exp(float x) {
    if (x < -87.33654475f)
        return 0;
    float u = x * 1.4426950408889634f, r = u - std::floor(u);
    float v = std::fma(r, -0.079204240219773236f, -0.22433836478672356f);
    v = std::fma(r, v, 0.30354260500649682f);
    v = std::fma(r, v, 0.00010703434948458272f);
    return std::bit_cast<float>(int(std::fma(8388608.f, u - v, 1065353216.f)));
}
inline float precise_exp(float x) {
    if (x < -104.f)
        return 0;
    float n = std::floor(std::fma(x, 1.4426950408889634f, 0.5f));
    float t = std::fma(-n, 0.693147180559945f, x);
    t = std::fma(n, 0x1.05c61p-29f, t);
    float u = std::fma(t, .00828929059f, .0418978221f);
    u = std::fma(t, u, .166676521f);
    u = std::fma(t, u, .499991506f);
    u = std::fma(t, u, .999999701f);
    return std::ldexp(std::fma(t, u, 1.f), int(n));
}
T attention_op(T q, T k, T v, bool causal = false, int kvheads = 0) {
    int m = q.size(1), n = k.size(1), heads = q.size(2), d = q.size(3);
    if (!kvheads)
        kvheads = heads;
    bool reduced = q.type == BF;
    int pitch = heads * d, bpitch = kvheads * d;
    int qt = m >= 768 ? 256 : m >= 192 ? 64 : 32;
    float scale = float(1. / std::sqrt(double(d)));
    T z = empty_like(q);
    require(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && k.dims == v.dims &&
                k.size(2) == kvheads && k.size(3) == d,
            "Bad attention shape");
    int parts = (m + qt - 1) / qt;
#pragma omp parallel for schedule(dynamic)
    for (int task = 0; task < heads * parts; task++) {
        int h = task / parts, start = task % parts * qt, rows = min(qt, m - start),
            kh = h * kvheads / heads;
        int nb = min(n, 512);
        T buf({rows, nb}, FP), dst({rows, d}, FP), prob({rows, nb}, q.type);
        vector<float> den(rows), mx(rows, -INFINITY);
        int end = causal && m > 512 ? min(n, start + rows) : n;
        for (int j = 0; j < end; j += 512) {
            int cols = min(512, n - j);
            int qo = start * pitch + h * d, ko = j * bpitch + kh * d;
            if (reduced)
                cblas_gemm_bf16bf16f32(101, 111, 112, rows, cols, d, 1, q.b() + qo, pitch,
                                       k.b() + ko, bpitch, 0, buf.f(), cols);
            else
                cblas_sgemm(101, 111, 112, rows, cols, d, 1, q.f() + qo, pitch, k.f() + ko, bpitch,
                            0, buf.f(), cols);
            for (int i = 0; i < rows; i++) {
                float *p = buf.f() + i * cols, top = mx[i];
                for (int l = 0; l < cols; l++) {
                    p[l] = causal && j + l > start + i ? -INFINITY : p[l] * scale;
                    top = max(top, p[l]);
                }
                int lanes = wide ? 16 : 8, block = reduced ? 2 * lanes : lanes;
                float sums[32]{};
                int l = 0;
                for (; l < cols / lanes * lanes; l++) {
                    float a = reduced ? fast_exp(p[l] - top) : precise_exp(p[l] - top);
                    sums[l % block] += a;
                    prob.put(i * cols + l, a);
                }
                for (int t = block / 2; t; t /= 2)
                    for (int u = 0; u < t; u++)
                        sums[u] += sums[u + t];
                float total = sums[0];
                for (; l < cols; l++) {
                    float a = float(std::exp(double(p[l] - top)));
                    total += a;
                    prob.put(i * cols + l, a);
                }
                if (j) {
                    float ratio = std::exp(mx[i] - top);
                    total = std::fma(den[i], ratio, total);
                    for (int l = 0; l < d; l++)
                        dst.f()[i * d + l] *= ratio;
                }
                den[i] = total;
                mx[i] = top;
            }
            if (reduced)
                cblas_gemm_bf16bf16f32(101, 111, 111, rows, d, cols, 1, prob.b(), cols, v.b() + ko,
                                       bpitch, j ? 1 : 0, dst.f(), d);
            else
                cblas_sgemm(101, 111, 111, rows, d, cols, 1, prob.f(), cols, v.f() + ko, bpitch,
                            j ? 1 : 0, dst.f(), d);
        }
        for (int i = 0; i < rows; i++) {
            float scale = 1.f / den[i];
            for (int l = 0; l < d; l++)
                z.put((start + i) * pitch + h * d + l, dst.f()[i * d + l] * scale);
        }
    }
    return z;
}
