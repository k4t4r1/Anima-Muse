// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "request.h"
#include <bit>
#include <numeric>
#include <algorithm>
#include <limits>
#include <memory>
#include <array>
#include <tuple>
#include <cstring>
#include <cmath>
#include <omp.h>
using H = uint16_t;
using std::min, std::max;
enum Type { BF, FP, INT };
inline float fp(H a) { return std::bit_cast<float>(unsigned(a) << 16); }
inline H bf(float f) {
    unsigned u = std::bit_cast<unsigned>(f);
    if ((u & 0x7fffffff) > 0x7f800000)
        return 65535;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
inline float round_bf(float f) { return fp(bf(f)); }
inline int64_t product(const Shape &s) {
    int64_t n = 1;
    for (auto d : s) {
        require(d >= 0 && d <= INT64_MAX / max<int64_t>(n, 1) / 4, "Tensor size overflow");
        n *= d;
    }
    return n;
}
struct T {
    std::shared_ptr<void> owner;
    char *p = nullptr;
    Shape dims, step;
    Type type = BF;
    int dim() const { return dims.size(); }
    int64_t size(int d) const { return dims.at(d < 0 ? dim() + d : d); }
    int64_t numel() const { return product(dims); }
    int bytes() const { return type == BF ? 2 : 4; }
    size_t nbytes() const { return numel() * bytes(); }
    template <class U> U *data_ptr() const { return reinterpret_cast<U *>(p); }
    H *b() const { return data_ptr<H>(); }
    float *f() const { return data_ptr<float>(); }
    float get(size_t i) const { return type == BF ? fp(b()[i]) : f()[i]; }
    void put(size_t i, float x) {
        if (type == BF)
            b()[i] = bf(x);
        else
            f()[i] = x;
    }
    bool defined() const { return p; }
    void reset() { *this = T(); }
    void layout() {
        step.resize(dim());
        int64_t t = 1;
        for (int d = dim() - 1; d >= 0; d--) {
            step[d] = t;
            t *= dims[d];
        }
    }
    T() = default;
    T(Shape s, Type ty = BF, void *external = nullptr) : dims(std::move(s)), type(ty) {
        size_t n = nbytes();
        layout();
        if (external) {
            p = (char *)external;
            return;
        }
        void *v = nullptr;
        if (posix_memalign(&v, 64, max<size_t>(64, n)))
            throw std::bad_alloc();
        owner = {v, free};
        p = (char *)v;
    }
    bool is_contiguous() const {
        int64_t t = 1;
        for (int d = dim() - 1; d >= 0; d--) {
            if (dims[d] > 1 && step[d] != t)
                return false;
            t *= dims[d];
        }
        return true;
    }
    T slice(int d, int64_t a, int64_t end = INT64_MAX) const {
        if (d < 0)
            d += dim();
        end = min(end, size(d));
        require(a >= 0 && end >= a, "Invalid tensor slice");
        T z = *this;
        z.dims[d] = end - a;
        z.p += a * step[d] * bytes();
        return z;
    }
    T select(int d, int index) const {
        if (index < 0)
            index += size(d);
        auto z = slice(d, index, index + 1);
        require(z.size(d) == 1, "Bad index");
        z.dims.erase(z.dims.begin() + d);
        z.step.erase(z.step.begin() + d);
        return z;
    }
    T operator[](int index) const { return select(0, index); }
    void copy_(const T &src) const {
        require(type == src.type && dims == src.dims, "Tensor copy mismatch");
        if (is_contiguous() && src.is_contiguous()) {
            std::memcpy(p, src.p, nbytes());
            return;
        }
        int d = 0;
        while (d < dim() && dims[d] == 1)
            d++;
        for (int i = 0; i < size(d); ++i)
            select(d, i).copy_(src.select(d, i));
    }
    T clone() const {
        T z(dims, type);
        z.copy_(*this);
        return z;
    }
    T contiguous() const { return is_contiguous() ? *this : clone(); }
    T view(Shape shape) const {
        T z = contiguous();
        auto i = std::find(shape.begin(), shape.end(), -1);
        if (i != shape.end()) {
            *i = 1;
            *i = numel() / product(shape);
        }
        require(numel() == product(shape), "Invalid reshape");
        z.dims = shape;
        z.layout();
        return z;
    }
    T reshape(Shape shape) const { return view(shape); }
    vector<T> chunk(int n, int d) const {
        vector<T> v;
        int sz = size(d) / n;
        require(sz * n == size(d), "Unequal chunks");
        for (int i = 0; i < n; i++)
            v.push_back(slice(d, i * sz, i * sz + sz));
        return v;
    }
    T to(Type ty) const {
        if (ty == type)
            return *this;
        T a = contiguous(), z(dims, ty);
        auto n = numel();
        if (ty == FP) {
#pragma omp parallel for if (n >= 131072)
            for (int64_t i = 0; i < n; i++)
                z.f()[i] = fp(a.b()[i]);
        } else {
#pragma omp parallel for if (n >= 131072)
            for (int64_t i = 0; i < n; i++)
                z.b()[i] = bf(a.f()[i]);
        }
        return z;
    }
    T &add_(const T &a) {
        require(dims == a.dims && type == a.type && is_contiguous() && a.is_contiguous(),
                "add shape mismatch");
        auto n = numel();
        if (type == BF) {
#pragma omp parallel for if (n >= 65536)
            for (int64_t i = 0; i < n; ++i)
                b()[i] = bf(fp(b()[i]) + fp(a.b()[i]));
        } else {
            for (int64_t i = 0; i < n; ++i)
                f()[i] += a.f()[i];
        }
        return *this;
    }
    T &addcmul_(const T &scale, const T &y) {
        require(dims == y.dims && type == BF && scale.numel() == size(-1),
                "Residual shape mismatch");
        auto n = numel();
        int k = size(-1);
#pragma omp parallel for
        for (int64_t i = 0; i < n; i += k)
            for (int j = 0; j < k; j++)
                b()[i + j] = bf(fp(b()[i + j]) + fp(scale.b()[j]) * fp(y.b()[i + j]));
        return *this;
    }
    bool zero() const {
        T a = contiguous();
        return std::all_of(a.b(), a.b() + a.numel(), [](H x) { return !(x & 32767); });
    }
};
inline T empty_like(const T &x) { return T(x.dims, x.type); }
inline T zeros(Shape s, Type t = BF) {
    T z(s, t);
    memset(z.p, 0, z.nbytes());
    return z;
}
inline H *ptr(const T &x) {
    require(x.type == BF && x.is_contiguous(), "BF16 buffer expected");
    return x.b();
}
using Pair = std::pair<T, T>;
extern "C" {
void cblas_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float,
                 float *, int);
void cblas_gemm_bf16bf16f32(int, int, int, int, int, int, float, const H *, int, const H *, int,
                            float, float *, int);
void vsPow(int, const float *, const float *, float *);
void vsSin(int, const float *, float *);
void vsCos(int, const float *, float *);
void vsLn(int, const float *, float *);
void vsExp(int, const float *, float *);
void vsPowx(int, const float *, float, float *);
}
