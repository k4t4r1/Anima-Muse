// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#include "dnn.h"
#include <dnnl.hpp>
namespace {
using namespace dnnl;
using md = memory::desc;
using tag = memory::format_tag;
using dt = memory::data_type;
engine &cpu() {
    static engine e(engine::kind::cpu, 0);
    return e;
}
memory convert(memory x, md dst, stream &s) {
    if (x.get_desc() == dst)
        return x;
    memory y(dst, cpu());
    reorder(x, y).execute(s, x, y);
    return y;
}
} // namespace
T blinear(T x, T w, T bias) {
    int k = w.size(1), n = w.size(0), m = x.numel() / k;
    auto shape = x.dims;
    shape.back() = n;
    T z(shape);
    // A single query row uses paired BF16 dot products and a 16-lane tree reduction.
    if (m == 1 && k % 32 == 0 && !bias.defined()) {
#pragma omp parallel for
        for (int i = 0; i < n; i++) {
            float sums[16]{};
            for (int j = 0; j < k; j += 32)
                for (int h = 0; h < 16; h++) {
                    int t = j + 2 * h;
                    sums[h] += fp(x.b()[t + 1]) * fp(w.b()[i * k + t + 1]);
                    sums[h] += fp(x.b()[t]) * fp(w.b()[i * k + t]);
                }
            for (int len = 8; len >= 4; len /= 2)
                for (int t = 0; t < len; t++)
                    sums[t] += sums[t + len];
            z.b()[i] = bf((sums[0] + sums[1]) + (sums[2] + sums[3]));
        }
        return z;
    }
    auto &e = cpu();
    stream s(e);
    memory a({{m, k}, dt::bf16, tag::ab}, e, ptr(x)), b({{k, n}, dt::bf16, tag::ba}, e, ptr(w)),
        c({{m, n}, dt::bf16, tag::ab}, e, ptr(z));
    primitive_attr attr;
    if (bias.defined()) {
        for (int i = 0; i < m; i++)
            std::memcpy(z.b() + i * n, bias.b(), 2 * n);
        post_ops ops;
        ops.append_sum(1.f);
        attr.set_post_ops(ops);
    }
    matmul::primitive_desc desc(e, a.get_desc(), b.get_desc(), c.get_desc(), attr);
    matmul(desc).execute(s, {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, b}, {DNNL_ARG_DST, c}});
    s.wait();
    return z;
}
T convolution(T x, T w, T b, bool avx2) {
    int k = w.size(-1), pad = k / 2, co = w.size(0);
    require(x.dim() == 4 && w.dim() == 4 && w.size(1) == x.size(1) && b.numel() == co &&
                w.size(2) == k,
            "Conv shape mismatch");
    T y({1, co, x.size(2), x.size(3)});
    x = x.contiguous();
    w = w.contiguous();
    // Use the 2-thread crossover even for 1x1 convolutions on a single CPU.
    // Switching back to im2col there changes the VAE's BF16 rounding.
    if (avx2 && x.numel() <= 20480) {
        // FP32 channels-last im2col for small convolutions.
        int ci = x.size(1), h = x.size(2), width = x.size(3), dim = ci * k * k;
        T a = zeros({h * width, dim}, FP), u({co, dim}, FP), z({h * width, co}, FP);
        for (int o = 0; o < co; o++)
            for (int j = 0; j < k * k; j++)
                for (int i = 0; i < ci; i++)
                    u.f()[o * dim + j * ci + i] = w.get((o * ci + i) * k * k + j);
        for (int r = 0; r < h * width; r++) {
            for (int o = 0; o < co; o++)
                z.f()[r * co + o] = b.get(o);
            for (int j = 0; j < k * k; j++) {
                int t = r / width + j / k - pad, s = r % width + j % k - pad;
                if (t >= 0 && s >= 0 && t < h && s < width)
                    for (int i = 0; i < ci; i++)
                        a.f()[r * dim + j * ci + i] = x.get((i * h + t) * width + s);
            }
        }
        cblas_sgemm(101, 111, 112, h * width, co, dim, 1, a.f(), dim, u.f(), dim, 1, z.f(), co);
        for (int i = 0; i < co; i++)
            for (int r = 0; r < h * width; r++)
                y.b()[i * h * width + r] = bf(z.f()[r * co + i]);
        return y;
    }
    auto &e = cpu();
    stream s(e);
    auto type = avx2 ? dt::f32 : dt::bf16;
    auto layout = avx2 ? tag::nhwc : tag::any;
    auto dst = md(y.dims, type, layout);
    convolution_forward::primitive_desc desc(
        e, prop_kind::forward_training, algorithm::convolution_direct, md(x.dims, type, layout),
        md(w.dims, type, tag::any), md(b.dims, type, tag::a), dst, {1, 1}, {pad, pad}, {pad, pad});
    auto src = convert(memory({x.dims, dt::bf16, tag::nchw}, e, ptr(x)), desc.src_desc(), s);
    auto weights =
        convert(memory({w.dims, dt::bf16, tag::oihw}, e, ptr(w)), desc.weights_desc(), s);
    auto bias = convert(memory({b.dims, dt::bf16, tag::a}, e, ptr(b)), desc.bias_desc(), s);
    memory out(desc.dst_desc(), e);
    convolution_forward(desc).execute(s, {{DNNL_ARG_SRC, src},
                                          {DNNL_ARG_WEIGHTS, weights},
                                          {DNNL_ARG_BIAS, bias},
                                          {DNNL_ARG_DST, out}});
    memory plain({y.dims, dt::bf16, tag::nchw}, e, ptr(y));
    reorder(out, plain).execute(s, out, plain);
    s.wait();
    return y;
}
