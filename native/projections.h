// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
// Configure prebuilt kernels before allocating per-thread scratch.
struct Library {
    void *h;
    Library(string path, const Request &r) : h(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        if (!h)
            throw std::runtime_error(dlerror());
        get<void (*)(int, int)>("anima_configure")(r.rows, r.threads);
    }
    ~Library() { dlclose(h); }
    template <class F> F get(const char *name) const {
        auto ptr = dlsym(h, name);
        if (!ptr)
            throw std::runtime_error(dlerror());
        return reinterpret_cast<F>(ptr);
    }
};

struct Branch {
    T ctx;
    int valid;
    map<string, Pair> cache;
};
T pad_rows(T x, int rows) {
    if (x.size(1) == rows)
        return x.contiguous();
    auto shape = x.dims;
    require(shape[1] < rows, "Invalid kernel shape");
    shape[1] = rows;
    T t = zeros(shape, x.type);
    t.slice(1, 0, x.size(1)).copy_(x);
    return t;
}
struct Projections {
    Weights &w;
    const Request &r;
    const bool wide, exact, standard;
    const int rows;
    Library gemm;
    std::unique_ptr<Library> norm, attention, quant;
    T scratch, aux, lut;
    Projections(Weights &weights, int tokens)
        : w(weights), r(w.req), wide(r.backend == "avx512"), exact(r.mode == "exact"),
          standard(tokens == 1792), rows(r.rows), gemm(r.kernel_dir + "/gemm.so", r) {
        require(rows == gemm.get<int (*)()>("anima_rows")() && rows > 0 && rows <= 1792,
                "Invalid kernel shape");
        require(r.threads > 0 && rows % (wide ? 14 : 4) == 0 &&
                    (!wide || exact || rows == 1792 || rows % 42 == 0),
                "Bad kernel tile");
        auto lib = [this](string n) {
            return std::make_unique<Library>(r.kernel_dir + "/" + n + ".so", r);
        };
        int64_t words = 30 * 1024 * 1024 / 2;
        if (!exact)
            quant = lib("quant");
        if (wide) {
            norm = lib("normalize");
            attention = lib("attention");
            words = rows * (exact ? 2048 : 8192) + gemm.get<int (*)()>("anima_stripe_words")();
            if (!exact)
                words = max<int64_t>(words, (rows + 6) * 4096 + 512 * 4096 + 16384);
            if (standard && exact)
                words = max<int64_t>(words, attention->get<int (*)()>("anima_attention_words")());
        }
        scratch = T({words}, BF);
        require((uintptr_t(ptr(scratch)) & 63) == 0, "Invalid kernel shape");
        if (wide && exact) {
            lut = T({65536}, INT);
            std::copy_n(act().gelu.data(), 65536, lut.data_ptr<int>());
        }
    }
    bool quantized(int block, bool mlp = false) const {
        return !exact && block >= 2 && block < 26 && (mlp || r.mode == "fast-turbo");
    }
    void normalize(T x, const T &gamma, const Pair &cs = {}) {
        require(x.size(-1) == 128 && gamma.numel() == 128, "Invalid kernel shape");
        const float *a = cs.first.defined() ? cs.first.data_ptr<float>() : nullptr;
        const float *b = cs.second.defined() ? cs.second.data_ptr<float>() : nullptr;
        if (wide)
            norm->get<void (*)(H *, const H *, const float *, const float *, int, int)>("fused")(
                ptr(x), ptr(gamma), a, b, x.size(1) * 16, 0);
        else
            gemm.get<void (*)(H *, const H *, const float *, const float *)>("normalize")(
                ptr(x), ptr(gamma), a, b);
    }
    T linear(T x, string key, int block, bool kv = false, bool mlp = false) {
        if (kv && wide)
            return w.lin(x, key);
        T weight = w[key + ".weight"];
        const int n = weight.size(0), k = weight.size(1), length = x.size(1);
        require(x.size(0) == 1 && x.size(2) == k && weight.dim() == 2 && length > 0,
                "Invalid kernel shape");
        T output = T({1, length, n}, BF);
        bool fast = quantized(block, mlp);
        auto &api = fast ? *quant : gemm;
        int step = kv ? 512 : rows;
        for (int start = 0; start < length; start += step) {
            int count = min(length - start, step), m = kv ? max(64, (count + 3) / 4 * 4) : rows;
            T a = pad_rows(x.slice(1, start, start + count), m);
            T result = output.slice(1, start, start + count);
            T y = count == m ? result : T({1, m, n}, BF);
            if (wide) {
                require(k == 2048 || k == 8192, "Invalid kernel shape");
                api.get<void (*)(const H *, const H *, H *, int, int, H *)>(
                    fast ? "single_vnni" : "single")(ptr(a), ptr(weight), ptr(y), n, k,
                                                     ptr(scratch));
            } else {
                api.get<void (*)(const H *, const H *, H *, float *, int, int, int)>(
                    fast ? "linear_w8a7" : "linear")(
                    ptr(a), ptr(weight), ptr(y), reinterpret_cast<float *>(ptr(scratch)), m, n, k);
            }
            if (count != m)
                result.copy_(y.slice(1, 0, count));
        }
        return output;
    }
    T self(T x, string key, const Pair &cs, int block) {
        int length = x.size(1);
        T qkv = T({3, 1, length, 16, 128}, BF);
        auto a = w[key + "q_proj.weight"], b = w[key + "k_proj.weight"],
             c = w[key + "v_proj.weight"];
        bool fast = quantized(block);
        auto &api = fast ? *quant : gemm;
        for (int i = 0; i < length; i += rows) {
            int count = min(rows, length - i);
            T input = pad_rows(x.slice(1, i, i + count), rows);
            auto dest = qkv.slice(2, i, i + count);
            bool direct = dest.is_contiguous() && count == rows;
            T tile = direct ? dest : T({3, 1, rows, 16, 128}, BF);
            if (wide) {
                api.get<void (*)(const H *, const H *, const H *, const H *, H *, H *)>(
                    fast ? "joint_vnni" : "joint")(ptr(input), ptr(a), ptr(b), ptr(c), ptr(tile),
                                                   ptr(scratch));
            } else {
                api.get<void (*)(const H *, const H *, const H *, const H *, H *, H *, H *, float *,
                                 int, int, int)>(fast ? "joint_w8a7" : "joint")(
                    ptr(input), ptr(a), ptr(b), ptr(c), ptr(tile[0]), ptr(tile[1]), ptr(tile[2]),
                    reinterpret_cast<float *>(ptr(scratch)), rows, 2048, 2048);
            }
            Pair angles{pad_rows(cs.first.slice(1, i, i + count), rows),
                        pad_rows(cs.second.slice(1, i, i + count), rows)};
            normalize(tile[0], w[key + "q_norm.weight"], angles);
            normalize(tile[1], w[key + "k_norm.weight"], angles);
            if (!direct)
                dest.copy_(tile.slice(2, 0, count));
        }
        T z;
        if (standard && wide) {
            z = T({1, length, 2048}, BF);
            if (exact)
                attention->get<void (*)(const H *, const H *, const H *, H *, H *)>(
                    "packed_attention")(ptr(qkv[0]), ptr(qkv[1]), ptr(qkv[2]), ptr(z),
                                        ptr(scratch));
            else
                attention->get<void (*)(const H *, const H *, const H *, H *, int, int, int)>(
                    "image_attention")(ptr(qkv[0]), ptr(qkv[1]), ptr(qkv[2]), ptr(z), 2048, 128, 1);
        } else {
            z = attention_op(qkv[0], qkv[1], qkv[2]).reshape({1, length, 2048}).contiguous();
        }
        qkv.reset();
        return linear(z, key + "output_proj", block);
    }
    T cross(T x, string key, Branch &branch, int block) {
        auto project = [&](string a, T y) {
            T z = linear(y, key + a + "_proj", block, a != "q").view({1, -1, 16, 128});
            if (a == "v")
                return z;
            if (a == "q" && wide && standard)
                normalize(z, w[key + "q_norm.weight"]);
            else
                z = w.rms(z, key + a + "_norm");
            return z;
        };
        T q = project("q", x), k, v, z;
        bool small = wide && standard && branch.valid <= 64 && branch.ctx.size(1) == 512;
        if (branch.cache.count(key)) {
            auto &pair = branch.cache.at(key);
            k = pair.first;
            v = pair.second;
        } else {
            k = project("k", branch.ctx);
            v = project("v", branch.ctx);
            if (small && k.slice(1, 64).zero() && v.slice(1, 64).zero()) {
                k = k.slice(1, 0, 64).clone();
                v = v.slice(1, 0, 64).clone();
                branch.cache[key] = {k, v};
            }
        }
        if (small && k.size(1) == 64) {
            z = empty_like(q);
            attention->get<void (*)(const H *, const H *, const H *, H *, int)>("attention")(
                ptr(q), ptr(k), ptr(v), ptr(z), 32);
        } else {
            z = attention_op(q, k, v);
        }
        return linear(z.reshape({1, -1, 2048}).contiguous(), key + "output_proj", block);
    }
    // Both branches use the same weights in one pass. No reduction crosses branches.
    void mlp(vector<T> &states, const vector<T> &chunks, const string &p, int block) {
        auto mod = [&](T x) { return modnorm(x, chunks); };
        const int length = states.front().size(1);
        vector<T> hidden;
        string first = p + "mlp.layer1", second = p + "mlp.layer2";
        bool paired = states.size() == 2;
        if (wide && exact) {
            T weight = w[first + ".weight"];
            int tiles = (length + rows - 1) / rows;
            for (size_t i = 0; i < states.size(); ++i)
                hidden.push_back(T({tiles, rows, 8192}, BF));
            if (paired) {
                require(standard, "Invalid kernel shape");
                if (!aux.defined())
                    aux = empty_like(scratch);
                T a = mod(states[0]), b = mod(states[1]);
                gemm.get<void (*)(const H *, const H *, const H *, H *, H *, H *, H *,
                                  const int *)>("cfg_up")(
                    ptr(a), ptr(b), ptr(weight), ptr(hidden[0]), ptr(hidden[1]), ptr(scratch),
                    ptr(aux), lut.data_ptr<int>());
            } else {
                T a = mod(states[0]);
                for (int j = 0; j < tiles; j++) {
                    T part = pad_rows(a.slice(1, j * rows, (j + 1) * rows), rows);
                    gemm.get<void (*)(const H *, const H *, H *, H *, const int *)>("mlp_up")(
                        ptr(part), ptr(weight), ptr(hidden[0][j]), ptr(scratch),
                        lut.data_ptr<int>());
                }
            }
            weight.reset();
            w.release();
            weight = w[second + ".weight"];
            if (paired) {
                T a = empty_like(states[0]), b = empty_like(states[1]);
                gemm.get<void (*)(const H *, const H *, const H *, H *, H *, H *, H *)>("cfg_down")(
                    ptr(hidden[0]), ptr(hidden[1]), ptr(weight), ptr(a), ptr(b), ptr(scratch),
                    ptr(aux));
                states[0].addcmul_(chunks[2], a);
                states[1].addcmul_(chunks[2], b);
            } else {
                T out = empty_like(states[0]);
                for (int j = 0; j < tiles; j++) {
                    auto part = out.slice(1, j * rows, (j + 1) * rows);
                    T tile = part.size(1) == rows ? part : T({1, rows, 2048}, BF);
                    gemm.get<void (*)(const H *, const H *, H *, H *)>("mlp_down")(
                        ptr(hidden[0][j]), ptr(weight), ptr(tile), ptr(scratch));
                    if (part.size(1) != rows)
                        part.copy_(tile.slice(1, 0, part.size(1)));
                }
                states[0].addcmul_(chunks[2], out);
            }
        } else {
            T y = linear(mod(states[0]), first, block, false, true);
            gelu_(y);
            w.release();
            states[0].addcmul_(chunks[2], linear(y, second, block, false, true));
        }
        w.release();
    }
};
