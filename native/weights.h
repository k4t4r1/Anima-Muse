// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// The AVX2 fallback uses eight FP32 vector accumulators per dot product.
// Anima's dense widths are multiples of 64, except the 68-element input.
T narrow_linear(T x, T w, T bias) {
    const int k = w.size(1), n = w.size(0), m = x.numel() / k;
    require(k % 64 == 0 || k == 68, "Unexpected BF16 dot size");
    Shape shape = x.dims;
    shape.back() = n;
    T z(shape);
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
        const H *row = w.b() + i * k;
        for (int j = 0; j < m; j++) {
            const H *in = x.b() + j * k;
            alignas(32) float a[64]{};
            for (int l = 0; l <= k - 64; l += 64)
                for (int h = 0; h < 64; h++)
                    a[h] += fp(row[l + h]) * fp(in[l + h]);
            for (int width = 32; width; width /= 2)
                for (int l = 0; l < width; l++)
                    a[l] += a[l + width];
            float value = a[0];
            for (int l = k / 64 * 64; l < k; l++)
                value += fp(in[l]) * fp(row[l]);
            z.b()[j * n + i] = bf(bias.defined() ? value + bias.get(i) : value);
        }
    }
    return z;
}
T matrix(const Entry &e) {
    auto p = e.file->base + e.begin;
    if (e.dtype == "BF16" && (uintptr_t(p) & 1) == 0)
        return T(e.shape, BF, p);
    if (e.dtype == "F32" && (uintptr_t(p) & 3) == 0)
        return T(e.shape, FP, p);
    T z(e.shape, FP);
    if (e.dtype == "F32")
        std::memcpy(z.p, p, z.nbytes());
    else
        for (int i = 0; i < z.numel(); i++) {
            H h;
            std::memcpy(&h, p + 2 * i, 2);
            z.f()[i] = e.dtype == "BF16" ? fp(h) : float(std::bit_cast<_Float16>(h));
        }
    return z;
}
struct Weights {
    const Table &table;
    const Request &req;
    map<string, T> patched;
    std::set<string> used;
    Weights(const Table &t, const Request &r) : table(t), req(r) {}
    void release() {
        patched.clear();
        for (auto &key : used) {
            auto &e = table.at(key);
            e.file->release(e.begin, e.end);
        }
        used.clear();
    }
    ~Weights() { release(); }
    T operator[](const string &key) {
        auto &e = table.at(key);
        used.insert(key);
        T base = matrix(e);
        auto it = req.patches.find(key);
        if (it == req.patches.end() || &table == &req.vae)
            return base;
        if (patched.count(key))
            return patched.at(key);
        vector<std::tuple<T, T, float>> patches;
        for (auto &p : it->second)
            patches.emplace_back(matrix(p.down).to(FP), matrix(p.up).to(FP), p.scale);
        T result = empty_like(base);
        int m = base.size(0), k = base.size(1), step = max(1, 524288 / k);
        for (int i = 0; i < m; i += step) {
            int count = min(m - i, step);
            T tmp = base.slice(0, i, i + count).to(FP);
            for (auto &[a, b, scale] : patches)
                cblas_sgemm(101, 111, 111, count, k, a.size(0), scale, b.f() + i * a.size(0),
                            a.size(0), a.f(), k, 1, tmp.f(), k);
            result.slice(0, i, i + count).copy_(tmp.to(BF));
            e.file->release(e.begin + i * k * 2, e.begin + (i + count) * k * 2);
        }
        for (auto &p : it->second)
            for (auto a : {&p.down, &p.up})
                a->file->release(a->begin, a->end);
        return patched[key] = result;
    }
    T lin(T x, const string &key) {
        T w = (*this)[key + ".weight"];
        int n = w.size(0), k = w.size(1), m = x.numel() / k;
        require(x.size(-1) == k && x.is_contiguous(), "Bad linear layer input");
        T z;
        if (x.type == BF) {
            T b = table.count(key + ".bias") ? (*this)[key + ".bias"] : T();
            return req.backend == "avx512" ? blinear(x, w, b) : narrow_linear(x, w, b);
        } else {
            Shape s = x.dims;
            s.back() = n;
            z = T(s, FP);
            T xf = x.to(FP), wf = w.to(FP);
            auto multiply = [&](int first, int count) {
                cblas_sgemm(101, 111, 112, count, n, k, 1, xf.f() + int64_t(first) * k, k,
                            wf.f(), k, 0, z.f() + int64_t(first) * n, n);
            };
            // In oneMKL 2026.2, AVX-512 SGEMM can accumulate the last
            // 1–3 Qwen rows differently depending on the worker count.
            // Keep the original 2T call intact. For 5–11 rows its tail
            // matches a separate short product. For longer inputs it
            // matches a full group of four, so recompute up to three
            // overlapping rows instead of allocating a padded matrix.
            if (&table == &req.encoder && req.backend == "avx512" && req.threads != 2 &&
                m > 4 && m % 4 && (m < 12 || req.threads > 2)) {
                const int tail = m < 12 ? m % 4 : 4;
                multiply(0, m - m % 4);
                multiply(m - tail, tail);
            } else {
                multiply(0, m);
            }
            z = z.to(x.type);
        }
        if (table.count(key + ".bias")) {
            T b = (*this)[key + ".bias"];
            for (int i = 0; i < m * n; i++)
                z.put(i, z.get(i) + b.get(i % n));
        }
        return z;
    }
    T rms(const T &x, string key) { return ::rms(x, (*this)[key + ".weight"]); }
    T embed(string key, const Shape &ids) {
        T w = (*this)[key];
        int d = w.size(1);
        T z({1, int64_t(ids.size()), d});
        for (size_t i = 0; i < ids.size(); ++i) {
            require(ids[i] >= 0 && ids[i] < w.size(0), "Invalid token");
            std::memcpy(z.b() + i * d, w.b() + ids[i] * d, d * 2);
        }
        release();
        return z;
    }
};
