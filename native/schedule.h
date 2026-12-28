// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "request.h"
#include <algorithm>
#include <cmath>

namespace sampling {
inline string scheduler_id(string name) {
    for (char &c : name) {
        if (c == '-' || c == ' ')
            c = '_';
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    }
    for (const char *id : {"simple", "normal", "sgm_uniform", "karras", "exponential", "beta"})
        if (name == id)
            return name;
    throw std::runtime_error(
        "Invalid scheduler: use simple, normal, sgm_uniform, karras, exponential or beta");
}

// Symmetric Beta(0.6,0.6) CDF on the left half. Integrate the binomial
// series of (1-x)^(-0.4) term by term. The tail decays at least geometrically.
inline double beta_left(double x) {
    constexpr double a = 0.6;
    static const double norm = std::tgamma(2 * a) / std::pow(std::tgamma(a), 2);
    double term = 1, sum = 1 / a;
    for (int k = 1; k <= 64; ++k) {
        term *= (k - a) * x / k;
        sum += term / (a + k);
        if (term < 1e-16)
            break;
    }
    return std::pow(x, a) * norm * sum;
}

// Select the nearest of 1,000 time grid points by comparing the requested
// probability against CDFs at cell boundaries. Break ties toward even indices.
inline int beta_index(int i, int steps) {
    if (i * 2 == steps)
        return 500;
    const bool right = 2 * i < steps;
    const double p = double(std::min(i, steps - i)) / steps;
    int lo = 0, hi = 499;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (beta_left((mid + 0.5) / 999) < p)
            lo = mid + 1;
        else
            hi = mid;
    }
    return right ? 999 - lo : lo;
}

} // namespace sampling
