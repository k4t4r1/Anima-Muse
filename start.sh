#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Opt-in first-run setup for the standard Turbo v1.2b preset.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    cat <<'HELP'
bash start.sh "a white fox in the snow" [draw options]
printf '%s' "a white fox" | bash start.sh - [draw options]
First use prepares the default Turbo v1.2b files (about 5.3 GiB of weights).
For other models or presets, use setup.sh and run.sh. See README.md.
HELP
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    '') usage >&2; exit 2 ;;
esac
prompt=$1
shift
if [[ ! -f bin/SHA256SUMS ]]; then
    echo "Source checkout: run bash scripts/build.sh or use the prebuilt Anima-Muse.zip." >&2
    exit 1
fi
if [[ ! -x bin/anima || ! -x bin/anima-tokens ]]; then
    sha256sum --quiet -c bin/SHA256SUMS >&2
    chmod +x bin/anima bin/anima-tokens
fi
if [[ $prompt == - ]]; then
    input=(--prompt-file -)
else
    input=(--prompt "$prompt")
fi
# Validate the arguments without consuming stdin or downloading any data.
bash run.sh draw muse.json --prompt "check" "$@" --dry-run >/dev/null
for arg in "$@"; do
    case "$arg" in
        --dry-run|--help|-h) exec bash run.sh draw muse.json "${input[@]}" "$@" ;;
    esac
done
needs_setup() {
    local digest file paths
    while read -r digest file; do
        [[ -s $file ]] || return 0
    done < native/runtime.sha256
    paths=$(jq -er '(.files[] | "models/" + (.path|split("/")|last)), (.tokenizer[] | "ComfyUI-master/" + .path)' models.json) || return 0
    while IFS= read -r file; do
        [[ -s $file ]] || return 0
    done <<< "$paths"
    return 1
}
if needs_setup; then
    echo "Preparing the default model and runtime. Existing files will be checked." >&2
    bash setup.sh >&2
fi
exec bash run.sh draw muse.json "${input[@]}" "$@" --json
