#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Compare decoded RGB against a freshly generated 2T image per backend.
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
command -v convert >/dev/null || { echo 'Install ImageMagick first.' >&2; exit 1; }
backend=${1:-auto}
which_case=${2:-R}
if (( $# >= 2 )); then shift 2; else set --; fi
inventory=$(bash run.sh draw muse.json test --backend "$backend" --threads auto --dry-run)
backend=$(jq -r .backend <<<"$inventory")
limit=$(jq -r .threads <<<"$inventory")
(( limit >= 2 )) || { echo 'Need at least two logical CPUs.' >&2; exit 1; }
if (( $# == 0 )); then
    for ((n=1; n<=limit && n<=5; n++)); do set -- "$@" "$n"; done
fi
for n in "$@"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] && (( n <= limit )) || { echo "Invalid thread count: $n" >&2; exit 2; }
done
cases=tests/thread-cases.json
if [[ $which_case == all ]]; then
    mapfile -t selected < <(jq -r 'keys_unsorted[]' "$cases")
else
    jq -e --arg k "$which_case" 'has($k)' "$cases" >/dev/null || { echo "Unknown case: $which_case" >&2; exit 2; }
    selected=("$which_case")
fi
mkdir -p output
out=$(mktemp -d output/threads-XXXXXXXX)
echo "$out"
for key in "${selected[@]}"; do
    jq --arg k "$key" '.[$k].config' "$cases" > "$out/$key.json"
    expected=$(jq -r --arg k "$key" --arg b "$backend" '.[$k].rgb_sha256_2t[$b]' "$cases")
    for n in 2 "$@"; do
        base="$out/$key-$backend-$n"
        [[ ! -e "$base.rgb" ]] || continue
        bash run.sh --config "$out/$key.json" --backend "$backend" --threads "$n" \
            --json -o "$base.png" > "$base.result"
        jq -e --arg b "$backend" --argjson n "$n" '.threads==$n and .backend==$b and .mode=="exact"' \
            "$base.result" >/dev/null
        bash run.sh --show-metadata "$base.png" | jq -e --argjson n "$n" \
            '.inference_revision==2 and .settings.threads==$n' >/dev/null
        convert "$base.png" -depth 8 "rgb:$base.rgb"
        test -s "$base.rgb"
        cmp "$out/$key-$backend-2.rgb" "$base.rgb"
        sha256sum "$base.rgb" | tee -a "$out/rgb.sha256"
        if [[ $n == 2 && ${ANIMA_CHECK_GOLDEN:-0} == 1 ]]; then
            echo "$expected  $base.rgb" | sha256sum -c -
        fi
    done
done
echo "All selected RGB outputs match 2T ($backend)"
