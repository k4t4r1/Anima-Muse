#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
mkdir -p output
out=$(mktemp -d output/test-XXXXXXXX)
bash run.sh check muse.json -n blurry --json >"$out/check.json" 2>"$out/check.log"
grep -q 'CFG 1 ignores' "$out/check.log"
jq -e '.ok' "$out/check.json" >/dev/null
bash run.sh check --config muse.json --json | jq -e '.ok' >/dev/null
printf '%s' 'a white fox in the snow' | bash run.sh draw muse.json --prompt-file - \
    --seed 2026 --size 96x128 --steps 1 --json -o "$out/test.png" >"$out/result.json"
jq -e '.seed==2026 and .size=="96x128" and .seconds>0 and .peak_rss_mib>0' "$out/result.json" >/dev/null
bash run.sh --from-png "$out/test.png" -o "$out/replay.png" --json >"$out/replay.json"
# Compare the PNG image data separately from output filenames and metadata.
if command -v convert >/dev/null; then
    for name in test replay; do
        convert "$out/$name.png" -depth 8 "rgb:$out/$name.rgb"
        test "$(wc -c <"$out/$name.rgb")" -eq 36864
    done
    cmp "$out/test.rgb" "$out/replay.rgb"
else
    echo 'Install ImageMagick to include an RGB comparison.' >&2
fi
echo "Inference and replay completed in $out"
