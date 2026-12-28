#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin
g++ -std=c++20 -O1 -Ibuild native/cli.cpp -o bin/anima -ldl -lz -lcrypto
g++ -std=c++20 -O3 -ffp-contract=off -fno-math-errno -fopenmp -mavx2 -mfma \
    -fPIC -shared native/engine.cpp native/dnn.cpp -Lbuild -Wl,--no-as-needed \
    -l:libmkl_intel_lp64.so.3 -l:libmkl_gnu_thread.so.3 -l:libmkl_core.so.3 \
    -l:libdnnl.so.3.6 -l:libsleef.so.3 -lgomp -lcrypto -ldl -o bin/engine.so
bash native/kernels.sh
sha256sum bin/{anima,anima-tokens,engine.so} bin/avx*/*.so >bin/SHA256SUMS
