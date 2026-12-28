#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 MALLOC_TRIM_THRESHOLD_=131072
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1 TOKENIZERS_PARALLELISM=false
if [[ ! -x bin/anima ]]; then
    echo 'Run bash setup.sh for a prebuilt release or bash scripts/build.sh for source. See README.md.' >&2
    exit 1
fi
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec bin/anima "$@"
