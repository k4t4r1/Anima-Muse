// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include <algorithm>
// Each kernel is loaded once per CLI invocation, before entering OpenMP.
static int ANIMA_ROWS = 0, ANIMA_THREADS = 0;
extern "C" void anima_configure(int rows, int threads) {
    ANIMA_ROWS = rows;
    ANIMA_THREADS = threads;
}
