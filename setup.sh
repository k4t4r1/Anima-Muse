#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    cat <<'HELP'
bash setup.sh [--runtime-only | --tokenizer-only | --shared-only | --all-models | --model FILE.safetensors]
  (default)       Runtime, shared assets and Turbo v1.2b (verify existing files and download missing ones)
  --runtime-only  Runtime only. Skips weights and all four Qwen/T5 tokenizer files
  --tokenizer-only Runtime and the four tokenizer files, no model weights
  --shared-only   Runtime, Qwen, VAE and tokenizer data
  --model FILE    Runtime, shared assets and the selected official model
  --all-models    Runtime, shared assets and all official Turbo models
HELP
}

mode=${1:-}
case "$mode" in
    -h|--help) usage; exit 0 ;;
    --build-only) mode=--runtime-only ;;  # Compatibility with older setups.
    --runtime-only|--tokenizer-only|--shared-only|--all-models|--model|'') ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $mode == --model ]]; then
    [[ $# == 2 ]] || { usage >&2; exit 2; }
elif [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi
[[ $(uname -sm) == "Linux x86_64" ]] || { echo 'Requires a Linux x86-64 host.' >&2; exit 1; }
for tool in curl jq unzip dpkg-deb sha256sum ldd; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md" >&2; exit 1; }
done
if [[ $mode == --model ]]; then
    jq -e --arg f "$2" '[.files[0],.additional_models[]] | any((.path|split("/")|last)==$f)' \
        models.json >/dev/null || { bash download.sh --help >&2; exit 2; }
fi

if [[ ! -f bin/SHA256SUMS ]]; then
    echo 'Source checkout: run bash scripts/build.sh first, or use the prebuilt Anima-Muse.zip. See docs/BUILD.md.' >&2
    exit 1
fi
mkdir -p build models loras output
sha256sum --quiet -c bin/SHA256SUMS
chmod +x bin/anima bin/anima-tokens

bash native/runtime.sh

export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for file in bin/anima bin/anima-tokens bin/engine.so bin/avx*/*.so; do
    deps=$(ldd "$file")
    if [[ $deps == *"not found"* ]]; then
        echo "$deps" >&2
        exit 1
    fi
done
bash run.sh --help >/dev/null

if [[ $mode != --runtime-only ]]; then
    bash download.sh "$@"
fi
case "$mode" in
    --runtime-only)
        echo 'Runtime ready. --runtime-only skips weights and tokenizer data.'
        if ! bash download.sh --check --tokenizer-only >/dev/null; then
            echo 'Four Qwen/T5 tokenizer files are required even if all weights are present.' >&2
            echo 'Run bash download.sh --tokenizer-only, or bash setup.sh --shared-only for Qwen and VAE too.' >&2
        else
            echo 'Tokenizer data verified. Check your preset with bash run.sh check PRESET.json'
        fi ;;
    --tokenizer-only) echo 'Runtime and tokenizer data ready. No weights downloaded.' ;;
    --shared-only) echo 'Shared assets ready. Place your Anima weights in models/ and select them with --model.' ;;
    --model) printf 'Ready. Try bash run.sh check muse.json --model %q\n' "$2" ;;
    *) echo 'Anima-Muse ready. Try bash run.sh check muse.json' ;;
esac
