#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Verify that parts, plain text and PNG replay reach the same tokenizer input and pixels.
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
command -v convert >/dev/null || { echo 'Install ImageMagick first.' >&2; exit 1; }
mkdir -p output
out=$(mktemp -d output/parts-XXXXXXXX)
echo "$out"
text="adult woman, short black hair, gentle slight smile, watercolor, waving, red scarf, wool coat, snowy forest"
bash run.sh save "$out/preset.json" --config examples/parts.json --size 96x128 --seed 2026
bash run.sh check "$out/preset.json" --json | jq -e \
    '.steps==4 and .scheduler=="sgm_uniform" and .sampler=="euler"' >/dev/null
printf '%s' waving | bash run.sh draw "$out/preset.json" --prompt-file - \
    --replace-base 'expressionless=gentle slight smile' -o "$out/parts.png"
bash run.sh --show-metadata "$out/parts.png" | jq -e --arg text "$text" \
    '.settings | .prompt==$text and .prompt_parts.composition=="waving" and .seed==2026' >/dev/null
bash run.sh --from-png "$out/parts.png" -o "$out/replay.png"
bash run.sh draw "$out/preset.json" --no-parts "$text" -o "$out/plain.png"
bash run.sh save "$out/again.json" --from-png "$out/parts.png"
jq -e '(.prompt_parts | has("composition") | not) and (.prompt_parts.base | contains("gentle slight smile"))' \
    "$out/again.json" >/dev/null
for opt in "--config" "--from-png"; do
    src="$out/again.json"
    [[ $opt == --config ]] || src="$out/parts.png"
    bash run.sh "$opt" "$src" --prompt 'reading' --dry-run | jq -e \
        '.prompt=="adult woman, short black hair, gentle slight smile, watercolor, reading, red scarf, wool coat, snowy forest"' >/dev/null
done
for variant in parts replay plain; do
    convert "$out/$variant.png" -depth 8 "rgb:$out/$variant.rgb"
    test "$(wc -c < "$out/$variant.rgb")" -eq 36864
done
cmp "$out/parts.rgb" "$out/replay.rgb"
cmp "$out/parts.rgb" "$out/plain.rgb"
sha256sum "$out/"*.rgb
