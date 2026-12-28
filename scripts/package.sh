#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Package committed sources only. Never collect a user's entire working tree.
set -euo pipefail
unset ZIPOPT UNZIP UNZIPOPT
umask 022
cd "$(dirname "$0")/.."
mode=${1:---standard}
case "$mode" in
    --standard) dest=dist ;;
    --offline) dest=dist/offline ;;
    *) echo "Usage: bash scripts/package.sh [--offline]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
git diff --quiet HEAD -- || { echo "Commit or set aside tracked changes before packaging." >&2; exit 1; }
sha256sum --quiet -c bin/SHA256SUMS
mkdir -p "$dest"
tmp=$(mktemp -d "$dest/.package-XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
pkg="$tmp/anima-muse"
mkdir -p "$pkg"/{models,loras,output,bin}
mapfile -t paths <native/package-files.txt
git archive HEAD -- "${paths[@]}" | tar -x -C "$pkg"
git rev-parse HEAD > "$pkg/REVISION"
files=(bin/anima bin/anima-tokens bin/engine.so bin/avx{2,512}/{gemm,quant}.so bin/avx512/{attention,normalize}.so)
cp --parents bin/SHA256SUMS "${files[@]}" "$pkg"
chmod 755 "$pkg/bin/anima" "$pkg/bin/anima-tokens"
chmod 644 "$pkg"/bin/{SHA256SUMS,engine.so} "$pkg"/bin/avx*/*.so
(cd "$pkg"; sha256sum --quiet -c bin/SHA256SUMS)
if [[ $mode == --offline ]]; then
    # Local-use cache, not a public release. All selected files must match the manifest.
    sha256sum --quiet -c native/runtime.sha256
    mkdir -p "$pkg/build/notices"
    while read -r digest file; do
        ln -s "$(realpath "$file")" "$pkg/$file"
    done <native/runtime.sha256
    for notice in LICENSE.txt runtime.txt sleef.txt; do
        test -s "build/notices/$notice"
    done
    cp build/notices/{LICENSE.txt,runtime.txt,sleef.txt,third-party-programs*.txt} "$pkg/build/notices/"
    while IFS=$'\t' read -r path digest; do
        file="ComfyUI-master/$path"
        echo "$digest  $file" | sha256sum --quiet -c -
        cp -L --parents "$file" "$pkg"
    done < <(jq -r '.tokenizer[] | [.path,.sha256] | @tsv' models.json)
    echo 'Local offline kit. Do not publish this cache as a GitHub release.' >&2
fi
(cd "$tmp"; zip -qXr Anima-Muse.zip anima-muse; unzip -tq Anima-Muse.zip)
mv "$tmp/Anima-Muse.zip" "$dest/Anima-Muse.zip"
(cd "$dest"; sha256sum Anima-Muse.zip > Anima-Muse.zip.sha256)
printf 'Created %s/Anima-Muse.zip\n' "$dest"
