#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
inventory=$(bash run.sh draw muse.json test --backend "${1:-auto}" --threads auto --dry-run)
backend=$(jq -r .backend <<<"$inventory")
workers=${2:-$(jq -r .threads <<<"$inventory")}
[[ $workers =~ ^[1-9][0-9]{0,2}$ ]] && (( workers >= 2 && workers <= 256 )) || exit 2
export OMP_NUM_THREADS=$workers OMP_THREAD_LIMIT=$workers MKL_NUM_THREADS=$workers
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
if [[ $backend == avx2 ]]; then
    export MKL_ENABLE_INSTRUCTIONS=AVX2 MKL_CBWR=AVX2 ONEDNN_MAX_CPU_ISA=AVX2 DNNL_MAX_CPU_ISA=AVX2
fi
tmp=$(mktemp -d build/thread-test-XXXXXXXX)
trap 'rm -f "$tmp/check"; rmdir "$tmp"' EXIT
g++ -std=c++20 -O3 -ffp-contract=off -fno-math-errno -Inative -fopenmp -mavx2 -mfma \
    tests/thread-kernels.cpp -Lbin -l:engine.so -Lbuild -Wl,--no-as-needed \
    -l:libmkl_intel_lp64.so.3 -l:libmkl_gnu_thread.so.3 -l:libmkl_core.so.3 \
    -l:libsleef.so.3 -Wl,-rpath-link,build -o "$tmp/check"
LD_LIBRARY_PATH="$PWD/bin:$PWD/build" "$tmp/check" "$backend" "$workers"
