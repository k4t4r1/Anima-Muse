#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Needs the default weights. Interrupt a private copy of the 11-job example.
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
mkdir -p output
out=$(mktemp -d output/morning-XXXXXXXX)
echo "$out"
bash run.sh save "$out/daily.json" --config muse.json --size 64x64 --steps 1 --seed random
bash run.sh save-parts "$out/基本衣装・室内.json" --outfit 'white dress, barefoot'
jq --arg d "$out/" '.preset=($d+"daily.json") | .jobs[0].parts[0]=($d+"基本衣装・室内.json") |
    .jobs[] |= (.output=($d+(.output|split("/")|last)) | .steps=1)' examples/queue.json > "$out/plan.json"
q=(bash run.sh queue "$out/plan.json" --json)
"${q[@]}" --dry-run | jq -e '.total==11 and .results[0].settings.prompt_parts.outfit=="white dress, barefoot"'
"${q[@]}" > "$out/partial.json" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
while [[ ! -f "$out/selfie_20261228_noon.png" ]]; do
    kill -0 "$pid"
    sleep .1
done
if "${q[@]}" --resume > "$out/busy.json" 2>/dev/null; then exit 1; fi
jq -e '.ok==false and (.error|contains("busy"))' "$out/busy.json"
kill -TERM "$pid"
if wait "$pid"; then exit 1; fi
trap - EXIT
jq -e '.ok==false and .completed==2' "$out/partial.json"
"${q[@]}" --status | jq -e '.completed==2 and .remaining==9'
sha256sum "$out/"*.png > "$out/before"
"${q[@]}" --resume > "$out/final.json"
jq -e '.ok and .completed==11 and .generated==9 and .remaining==0 and
    all(.results[]; .status=="done" and .seconds>0 and .peak_rss_mib>0 and (.seed|type=="number"))' "$out/final.json"
sha256sum -c "$out/before"
"${q[@]}" --resume | jq -e '.completed==11 and .generated==0'
if "${q[@]}" > "$out/repeat.json" 2>/dev/null; then exit 1; fi
# A different outfit under the same filename must not be mistaken for the original.
mv "$out/基本衣装・室内.json" "$out/original.json"
bash run.sh save-parts "$out/基本衣装・室内.json" --outfit "red dress"
if "${q[@]}" --resume > "$out/changes.json" 2>/dev/null; then exit 1; fi
jq -e '.results[0].status=="conflict" and .completed==10 and .generated==0' "$out/changes.json"
mv "$out/original.json" "$out/基本衣装・室内.json"
# Simulate a damaged file only inside the test directory.
cp "$out/selfie_20261228_trial.png" "$out/backup.png"
printf 'change' >> "$out/selfie_20261228_trial.png"
if "${q[@]}" --resume > "$out/corrupt.json" 2>/dev/null; then exit 1; fi
jq -e '.results[10].status=="conflict" and .completed==10 and .generated==0' "$out/corrupt.json"
mv "$out/backup.png" "$out/selfie_20261228_trial.png"
"${q[@]}" --status | jq -e '.completed==11 and .remaining==0'
echo 'Queue tests passed'
