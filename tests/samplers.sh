#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Integration tests with the default weights and ImageMagick.
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
command -v convert >/dev/null || { echo 'Install ImageMagick first.' >&2; exit 1; }
mkdir -p output
out=$(mktemp -d output/samplers-XXXXXXXX)
echo "$out"
for pair in euler:simple euler_ancestral:beta heun:normal dpmpp_2m:karras \
            dpmpp_2m_sde:exponential dpmpp_2m_sde:sgm_uniform; do
    id=${pair%:*}
    schedule=${pair#*:}
    base="$out/$id-$schedule"
    bash run.sh save "$base.json" --config muse.json --sampler "$id" --scheduler "$schedule" \
        --size 96x128 --steps 3 --seed 2026
    bash run.sh draw "$base.json" "a white fox in the snow" -o "$base.png" --json > "$base.run"
    jq -e --arg s "$id" --arg t "$schedule" '.sampler==$s and .scheduler==$t and .seed==2026' "$base.run" >/dev/null
    bash run.sh --show-metadata "$base.png" | jq -e --arg s "$id" --arg t "$schedule" \
      '.sampling_revision==2 and .effective_steps==3 and .initial_sigma==1 and .settings.sampler==$s and .settings.scheduler==$t and .scheduler==$t and (.sigmas|length)==4 and .sigmas[-1]==0' >/dev/null
    bash run.sh save "$base.restored.json" --from-png "$base.png"
    jq -e --arg s "$id" --arg t "$schedule" '.sampler==$s and .scheduler==$t and .seed==2026 and (has("prompt")|not)' \
        "$base.restored.json" >/dev/null
    bash run.sh --from-png "$base.png" -o "$base.replay.png" --json > "$base.replay"
    jq -e --arg s "$id" --arg t "$schedule" '.sampler==$s and .scheduler==$t' "$base.replay" >/dev/null
    for part in "$base" "$base.replay"; do
        convert "$part.png" -depth 8 "rgb:$part.rgb"
        test "$(wc -c < "$part.rgb")" -eq 36864
    done
    cmp "$base.rgb" "$base.replay.rgb"
    sha256sum "$base.rgb" | tee -a "$out/rgb.sha256"
done
test "$(cut -d' ' -f1 "$out/rgb.sha256" | sort -u | wc -l)" -eq 6
echo "All five samplers and six schedulers replayed exactly in $out"
