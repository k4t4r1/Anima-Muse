#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
usage(){
    echo "bash download.sh [--check] [--tokenizer-only | --shared-only | --all-models | --model FILE | --lora FILE ...]"
    jq -r '(.files[0], .additional_models[]) | "--model " + (.path | split("/") | last)' models.json
    jq -r '.loras[] | "--lora " + .path' models.json
}
mode=default check=no
names=()
while (( $# )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --check) check=yes ;;
        --tokenizer-only|--shared-only|--all-models)
            [[ $mode == default ]] || { usage >&2; exit 2; }
            mode=$1 ;;
        --model|--lora)
            [[ $# -ge 2 && ( $mode == default || ( $mode == --lora && $1 == --lora ) ) ]] || { usage >&2; exit 2; }
            mode=$1
            if [[ $mode == --model ]]; then
                jq -e --arg f "$2" '[.files[0],.additional_models[]] | any((.path|split("/")|last)==$f)' models.json >/dev/null || { usage >&2; exit 2; }
            else
                jq -e --arg f "$2" '.loras|any(.path==$f)' models.json >/dev/null || { usage >&2; exit 2; }
            fi
            names+=("$2");shift ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
fetch(){
    local path size hash dest url tmp
    IFS=$'\t' read -r path size hash <<< "$1"
    dest=$2
    if [[ $dest == ComfyUI-master ]]; then dest+=/"$path"; else dest+=/"${path##*/}"; fi
    url=$3/$path
    tmp=$dest.part
    if [[ $check == yes && ! -f $dest ]]; then
        echo "Missing file: $dest" >&2
        exit 1
    fi
    if [[ ! -e $dest && $check == no ]]; then
        mkdir -p "$(dirname "$dest")"
        [[ ! -L $tmp ]] || { echo "Refusing symlink: $tmp" >&2; exit 1; }
        if [[ ! -f $tmp ]] || (( $(stat -c%s "$tmp") < size )); then
            curl -fL --retry 3 -C - -o "$tmp" "$url"
        fi
        echo "$hash  $tmp" | sha256sum -c -
        ln "$tmp" "$dest"
        unlink "$tmp"
    else
        [[ $(stat -Lc%s "$dest") == "$size" ]] || { echo "Wrong size: $dest" >&2; exit 1; }
        echo "$hash  $dest" | sha256sum -c -
    fi
}
rows(){ jq -r "$1 | [.path,.size,.sha256] | @tsv" models.json; }
if [[ $mode == --lora ]]; then
    for f in "${names[@]}"; do
        fetch "$(jq -r --arg f "$f" '.loras[]|select(.path==$f)|[.path,.size,.sha256]|@tsv' models.json)" loras "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs/resolve/$(jq -r .lora_revision models.json)"
    done
    exit 0
fi
while IFS= read -r entry; do
    fetch "$entry" ComfyUI-master "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/$(jq -r .comfy_revision models.json)"
done < <(rows '.tokenizer[]')
if [[ $mode == --tokenizer-only ]]; then exit 0; fi
base="https://huggingface.co/circlestone-labs/Anima/resolve/$(jq -r .revision models.json)"
while IFS= read -r entry; do fetch "$entry" models "$base"; done < <(rows '.files[1:][]')
case $mode in
    --all-models) while IFS= read -r entry; do fetch "$entry" models "$base"; done < <(rows '(.files[0],.additional_models[])') ;;
    --model) fetch "$(jq -r --arg f "${names[0]}" '(.files[0],.additional_models[])|select((.path|split("/")|last)==$f)|[.path,.size,.sha256]|@tsv' models.json)" models "$base" ;;
    default) fetch "$(rows '.files[0]')" models "$base" ;;
esac
