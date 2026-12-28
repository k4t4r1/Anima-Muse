// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#include "dnn.h"
#include <iostream>
#include <set>
#include "numeric.h"
#include "weights.h"

extern "C" int MKL_Set_Num_Threads_Local(int);

int main(int argc, char **argv) try {
    require(argc == 3, "Expected backend and maximum worker count");
    Request req{};
    req.backend = argv[1];
    const int limit = std::stoi(argv[2]);
    require(limit >= 2 && limit <= 256, "Choose a worker count from 2 to 256");
    omp_set_dynamic(0);
    std::mt19937 gen(18819);
    auto input = [&](Shape shape, Type type = BF) {
        T a(shape, type);
        for (int i = 0; i < a.numel(); ++i)
            a.put(i, float(int32_t(gen())) / 2147483648.f);
        return a;
    };
    int comparisons = 0;
    auto compare = [&](string label, auto operation) {
        auto run = [&](int threads) {
            req.threads = threads;
            omp_set_num_threads(threads);
            MKL_Set_Num_Threads_Local(threads);
            return operation();
        };
        T ref = run(2);
        for (int t = 1; t <= limit; ++t) {
            if (t == 2)
                continue;
            T y = run(t);
            require(y.dims == ref.dims && y.type == ref.type && !memcmp(y.p, ref.p, ref.nbytes()),
                    label + " differs from 2T at " + to_string(t) + "T");
            ++comparisons;
        }
    };
    // Use the production encoder path with synthetic weights in a private memory file.
    for (auto [n, k] : {std::pair{1024, 1024}, {2048, 1024}, {3072, 1024},
                        {1024, 2048}, {1024, 3072}}) {
        T b = input({n, k});
        int fd = memfd_create("projection", MFD_CLOEXEC);
        require(fd >= 0 && write(fd, b.p, b.nbytes()) == ssize_t(b.nbytes()), "memfd failed");
        auto mapping = std::make_shared<Mapping>("/proc/self/fd/" + to_string(fd));
        close(fd);
        req.encoder["proj.weight"] = {mapping, {n, k}, 0, b.nbytes(), "BF16"};
        Weights weights(req.encoder, req);
        vector<int> sizes{49, 50, 55, 63, 65, 77, 91, 98, 103, 127, 201, 255, 313, 521};
        for (int m = 1; m <= 47; ++m)
            sizes.push_back(m);
        for (int m : sizes) {
            T x = input({1, m, k}, FP);
            compare("Qwen M,N,K=" + to_string(m) + "," + to_string(n) + "," + to_string(k),
                    [&] { return weights.lin(x, "proj"); });
        }
    }
    // Probe both sides of the VAE crossover at 20,480 input elements.
    for (int pixels : {48, 53, 54, 64, 96, 140, 192, 256, 384, 1024, 7168}) {
        T x = input({1, 384, 1, pixels}), w = input({1152, 384, 1, 1}), b = input({1152});
        compare("VAE pixels=" + to_string(pixels),
                [&] { return convolution(x, w, b, req.backend == "avx2"); });
    }
    std::cout << req.backend << ": " << comparisons << " kernel comparisons passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
