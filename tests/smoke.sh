#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset MUSE_THREADS MUSE_CPUS MUSE_MODE
for file in ./*.sh native/*.sh scripts/*.sh tests/*.sh; do bash -n "$file"; done
for file in *.json examples/*.json examples/parts/*.json native/defaults.json; do jq -e 'type=="object"' "$file" >/dev/null; done
# Verify that the scope of the linking permission survives packaging.
for file in LICENSE EXCEPTION.md THIRD_PARTY.md licenses/{Intel-Simplified-Software-License,Apache-2.0,oneDNN-Debian,SLEEF-Debian}.txt; do
    test -s "$file"
done
for file in native/*.{cpp,h} src/*/*.{cpp,h} src/runtime.h; do
    [[ $file == native/avx_mathfun.h || ! -f $file ]] && continue
    grep -qF 'EXCEPTION.md' "$file"
done
if grep -qF 'EXCEPTION.md' tokenizer/src/main.rs native/avx_mathfun.h; then exit 1; fi
grep -qF 'mkl-2026.2.0-' native/runtime.sh
sha256sum --quiet -c bin/SHA256SUMS
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
# Offline check: tokenizer-only must never inspect or fetch the shared weights.
cp download.sh "$tmp/"
mkdir "$tmp/ComfyUI-master"
printf abc >"$tmp/ComfyUI-master/token"
jq '.tokenizer=[{path:"token",size:3,sha256:"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]' models.json >"$tmp/models.json"
bash "$tmp/download.sh" --check --tokenizer-only >/dev/null
mv "$tmp/ComfyUI-master/token" "$tmp/saved"
if bash "$tmp/download.sh" --check --tokenizer-only 2>"$tmp/missing"; then exit 1; fi
grep -qF 'Missing file: ComfyUI-master/token' "$tmp/missing"
bash run.sh --help >"$tmp/help"
bash run.sh --show-metadata docs/images/fox.png | jq -e '.settings.seed==2026 and .settings.size=="512x896"' >/dev/null
# Pin the metadata-free Muse examples so an original upload cannot slip into a release.
sha256sum --quiet -c - <<'SUMS'
e2411938385c05a793e7da8de7d8c51ed2278b8ca375fb5d40c64ee93445dded  docs/images/muse-4steps.png
c7f8275fa912708ebc79e279d6285b4d2b265a7e6620a657eaec24030d6ff5ed  docs/images/muse-8steps.png
SUMS
# Compare shipped gallery metadata with the single example configuration.
for v in 1.1 1.2 1.2b; do
    image="docs/images/snowfox-v$v.png"
    grep -qF "($image)" README.md
    bash run.sh --show-metadata "$image" | jq -e --slurpfile preset examples/snowfox.json \
        --arg name "anima-turbo-v$v.safetensors" '
        .settings as $s | .inference_revision==2 and .sampling_revision==2 and
        .external_weights==[] and .external_loras==false and
        $s.model==$name and $s.loras==[] and
        ($preset[0] | del(.model,.threads,.backend) |
            to_entries | all(.[]; $s[.key]==.value))' >/dev/null
done
bash run.sh save "$tmp/preset.json" --config muse.json --seed 42 --threads 1 >/dev/null
jq -e '.seed==42 and .threads==1 and (has("prompt")|not) and (has("output")|not)' "$tmp/preset.json" >/dev/null
if bash run.sh save "$tmp/preset.json" --config muse.json 2>/dev/null; then exit 1; fi
if grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo; then
    bash run.sh --from-png docs/images/fox.png --backend auto --threads 1 --dry-run | \
        jq -e '.sampler=="euler" and .scheduler=="simple" and .steps==8' >/dev/null
    bash run.sh --from-png docs/images/fox.png --backend auto --threads 1 --sampler 'DPM++ 2M SDE' \
        --scheduler 'SGM Uniform' --steps 12 --dry-run | \
        jq -e '.sampler=="dpmpp_2m_sde" and .scheduler=="sgm_uniform" and .steps==12' >/dev/null
    jq 'del(.sampler,.scheduler)' muse.json > "$tmp/legacy.json"
    bash run.sh draw "$tmp/legacy.json" "winter" --dry-run | \
        jq -e '.sampler=="euler" and .scheduler=="simple"' >/dev/null
    for sampler in euler heun euler_ancestral dpmpp_2m dpmpp_2m_sde; do
        for scheduler in simple normal sgm_uniform karras exponential beta; do
            file="$tmp/$sampler-$scheduler.json"
            bash run.sh save "$file" --config muse.json --sampler "$sampler" \
                --scheduler "$scheduler" --steps 12 >/dev/null
            bash run.sh draw "$file" winter --dry-run | \
                jq -e --arg s "$sampler" --arg t "$scheduler" \
                '.sampler==$s and .scheduler==$t and .steps==12' >/dev/null
        done
    done
    bash run.sh --config "$file" --sampler euler_a --scheduler normal --steps 3 --dry-run | \
        jq -e '.sampler=="euler_ancestral" and .scheduler=="normal" and .steps==3' >/dev/null
    for field in sampler scheduler; do
        if bash run.sh "--$field" unknown --dry-run >/dev/null 2>&1; then exit 1; fi
        printf '{"%s":null}\n' "$field" > "$tmp/invalid.json"
        if bash run.sh --config "$tmp/invalid.json" --dry-run >/dev/null 2>&1; then exit 1; fi
    done
    # Only explicit parts persist. With no parts the original prompt stays untouched.
    parts="$tmp/parts.json"
    printf '\357\273\277fox, expressionless,\r\n' > "$tmp/base.txt"
    bash run.sh save "$parts" --config muse.json --base-file "$tmp/base.txt" \
        --composition sitting --outfit "red scarf" --background snow >/dev/null
    jq -e '.prompt_parts.composition=="sitting" and (has("prompt")|not)' "$parts" >/dev/null
    bash run.sh draw "$parts" --dry-run | jq -e '.prompt=="fox, expressionless, sitting, red scarf, snow"' >/dev/null
    printf 'waving\n' | bash run.sh draw "$parts" --prompt-file - --replace-base 'expressionless=smiling' \
        --replace-base 'fox=white fox' --background '' --outfit "coat" --dry-run | jq -e \
        '.prompt=="white fox, smiling, waving, coat" and (.prompt_parts|has("background")|not)' >/dev/null
    bash run.sh draw "$parts" --base dog --composition walking --dry-run | \
        jq -e '.prompt=="dog, walking, red scarf, snow"' >/dev/null
    bash run.sh draw "$parts" --no-parts '  cat, ' --dry-run | \
        jq -e '.prompt=="  cat, " and (has("prompt_parts")|not)' >/dev/null
    bash run.sh save "$tmp/plain.json" --config "$parts" --no-parts >/dev/null
    jq -e 'has("prompt_parts")|not' "$tmp/plain.json" >/dev/null
    printf '{"prompt":"jumping","prompt_parts":{"base":"fox","outfit":"scarf"}}' > "$tmp/cfg.json"
    bash run.sh --config "$tmp/cfg.json" --dry-run | jq -e '.prompt=="fox, jumping, scarf"' >/dev/null
    bash run.sh draw "$tmp/cfg.json" "running" --dry-run | jq -e '.prompt=="fox, running, scarf"' >/dev/null
    bash run.sh --config examples/parts.json --dry-run | jq -e \
        '.steps==4 and .scheduler=="sgm_uniform" and (.prompt|startswith("adult woman"))' >/dev/null
    reject() {
        if bash run.sh "$@" --dry-run </dev/null >/dev/null 2>&1; then
            echo "Expected rejection for $*" >&2
            exit 1
        fi
    }
    bash run.sh save "$tmp/outfit.json" --no-config --outfit "cape" --steps 30 >/dev/null
    bash run.sh save "$tmp/mix.json" --config muse.json --parts "$parts" --parts "$tmp/outfit.json" \
        --background beach >/dev/null
    bash run.sh draw "$tmp/mix.json" "walking" --dry-run | jq -e \
        '.prompt=="fox, expressionless, walking, cape, beach" and .steps==8' >/dev/null
    bash run.sh draw muse.json --parts "$tmp/outfit.json" --parts "$parts" --outfit boots --dry-run | \
        jq -e '.prompt=="fox, expressionless, sitting, boots, snow"' >/dev/null
    reject draw muse.json --parts muse.json
    reject draw muse.json
    # Part-only files never capture model settings or the default prompt.
    bash run.sh save-parts "$tmp/基本衣装・室内.json" --outfit "white dress, barefoot" >/dev/null
    jq -e '.=={"prompt_parts":{"outfit":"white dress, barefoot"}}' "$tmp/基本衣装・室内.json" >/dev/null
    reject save-parts "$tmp/bad.json" --steps 4
    reject save-parts "$tmp/bad.json" --outfit ''
    jq --arg d "$tmp/" '.jobs[].output |= ($d + (split("/")|last))' examples/queue.json >"$tmp/plan.json"
    bash run.sh queue "$tmp/plan.json" --dry-run --json | jq -e \
        '.total==11 and .generated==0 and .results[0].settings.prompt==
         "adult woman, short black hair, gentle slight smile, watercolor, reading a book by the window, white dress, barefoot, sunny living room"
         and .results[10].settings.sampler=="heun"' >/dev/null
    jq -n --arg dir "$tmp" '{preset:"muse.json",parts:["examples/parts/base.json"],
        jobs:[{parts:["examples/parts/standard.json",($dir+"/基本衣装・室内.json")],
               prompt:"smiling",output:($dir+"/morning.png"),seed:2026}]}' > "$tmp/q.json"
    bash run.sh queue "$tmp/q.json" --dry-run | jq -e \
        '.results[0].settings | .seed==2026 and .prompt=="adult woman, short black hair, expressionless, watercolor, smiling, white dress, barefoot"' >/dev/null
    bash run.sh queue "$tmp/q.json" --status | jq -e '.remaining==1 and .results[0].status=="pending"' >/dev/null
    for filter in '.jobs+=.jobs' '.jobs[0].unexpected=1' '.jobs[0].parts="bad"' '.jobs[0].steps=0' \
        '.jobs[0].output=null' '.jobs[0].prompt_file="-"' '.jobs=[]' '.jobs[0].prompt_parts={"base":3}'; do
        jq "$filter" "$tmp/q.json" >"$tmp/bad.json"
        reject queue "$tmp/bad.json"
    done
    test ! -e "$tmp/morning.png"
    test ! -e "$tmp/.anima-queue"
    printf keep > "$tmp/morning.png"
    if bash run.sh queue "$tmp/q.json" --resume --json >"$tmp/conflict" 2>/dev/null; then exit 1; fi
    jq -e '.ok==false and .results[0].status=="conflict" and .generated==0' "$tmp/conflict" >/dev/null
    test "$(cat "$tmp/morning.png")" = keep
    reject draw "$parts" scene --composition other
    reject draw "$parts" --replace-base 'missing=oops'
    reject draw "$parts" --base 'a a' --replace-base 'a=b'
    reject draw "$parts" --no-parts --outfit hat
    reject draw "$parts" --base-file - --prompt-file -
    reject draw "$parts" --base x --base-file "$tmp/base.txt"
    reject draw "$parts" --base '' --composition '' --outfit '' --background ''
    for invalid in 'null' '{"typo":"hat"}' '{"outfit":3}' '{"base":"a\u0000b"}'; do
        printf '{"prompt_parts":%s}\n' "$invalid" > "$tmp/invalid.json"
        reject draw "$tmp/invalid.json" scene
    done
    opts=(--dry-run -o "$tmp/test.png")
    bash run.sh draw "$tmp/preset.json" "winter" "${opts[@]}" > "$tmp/direct"
    printf 'winter' | bash run.sh draw --config "$tmp/preset.json" --prompt-file - "${opts[@]}" > "$tmp/stdin"
    cmp "$tmp/direct" "$tmp/stdin"
    bash start.sh "winter" --seed 42 "${opts[@]}" | jq -e '.prompt=="winter" and .seed==42' >/dev/null
    if bash run.sh draw muse.json snow --threads 0 --dry-run 2>/dev/null; then exit 1; fi
    if bash run.sh draw muse.json snow --cpus 0 --threads 1 --dry-run 2>/dev/null; then exit 1; fi
fi
echo 'Smoke tests passed'
