#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for isa in avx2 avx512; do
    mkdir -p "bin/$isa"
    flags=(-include src/runtime.h -std=c++17 -shared -fPIC -fopenmp -O3 -march=x86-64 -mavx2 -mfma -ffp-contract=off -fno-strict-aliasing)
    sources=(gemm quant)
    if [[ $isa == avx512 ]]; then
        flags+=(-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16)
        sources+=(attention normalize)
    else
        flags+=(-mno-avx512f)
    fi
    for name in "${sources[@]}"; do
        extra=()
        if [[ $name == normalize || ( $name == gemm && $isa == avx2 ) ]]; then extra+=(-fno-math-errno); fi
        if [[ $name == quant && $isa == avx512 ]]; then extra+=(-mavx512vnni); fi
        if [[ $name == attention ]]; then
            extra+=(-Lbuild -Wl,--no-as-needed -l:libmkl_intel_lp64.so.3
                    -l:libmkl_gnu_thread.so.3 -l:libmkl_core.so.3)
        fi
        g++ "${flags[@]}" "src/$isa/$name.cpp" "${extra[@]}" -o "bin/$isa/$name.so"
    done
done
