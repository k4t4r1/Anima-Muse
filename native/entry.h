// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
extern "C" void infer_v3(const Request &r, Output &out) {
    wide = r.backend == "avx512";
    omp_set_num_threads(r.threads);
    auto latent = denoise(r, r.sigmas);
    malloc_trim(0);
    std::cerr << "Decoding PNG\n";
    auto y = Decoder(r).decode(latent);
    int h = y.size(2), w = y.size(3), top = (h - r.height) / 2, left = (w - r.width) / 2;
    require(h >= r.height && w >= r.width && y.size(1) == 3, "Invalid decoder shape");
    out.rgb.resize(size_t(r.height) * r.width * 3);
    for (int i = 0; i < r.height; i++)
        for (int j = 0; j < r.width; j++)
            for (int c = 0; c < 3; c++) {
                float f = y.get((c * h + top + i) * w + left + j);
                if (!std::isfinite(f))
                    throw std::runtime_error("Non-finite pixels");
                out.rgb[(i * r.width + j) * 3 + c] =
                    std::clamp(std::nearbyint((f + 1) * 127.5f), 0.f, 255.f);
            }
}
