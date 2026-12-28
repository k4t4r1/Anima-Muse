#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Collect the pinned dependency sources for the Linux x86-64 release.
set -euo pipefail
unset ZIPOPT UNZIP UNZIPOPT
umask 022
cd "$(dirname "$0")/.."
git diff --quiet HEAD -- || { echo "Commit tracked changes before packaging." >&2; exit 1; }
mkdir -p dist
tmp=$(mktemp -d dist/.sources-XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
pkg=$tmp/dependency-sources
mkdir -p "$pkg"/{crates,cpp,debian}
cp native/dependency-sources.sha256 "$pkg/SHA256SUMS"
cp licenses/nlohmann-json.txt "$pkg/cpp/LICENSE.txt"
cp licenses/Rust.txt tokenizer/Cargo.lock "$pkg/crates/"
cp licenses/{oneDNN,SLEEF}-Debian.txt "$pkg/debian/"
cp docs/SOURCES.md "$pkg/README.md"
git rev-parse HEAD > "$pkg/REVISION"

# Cargo verifies the downloaded crates against Cargo.lock. Check that the
# target-specific set still agrees with the release manifest.
cargo metadata --locked --manifest-path tokenizer/Cargo.toml --format-version 1 \
  --filter-platform x86_64-unknown-linux-gnu >"$tmp/meta.json"
jq -r '.packages[] | select(.source != null) | "crates/\(.name)-\(.version).crate"' \
  "$tmp/meta.json" | LC_ALL=C sort >"$tmp/expected"
awk '$2 ~ /^crates\// {print $2}' "$pkg/SHA256SUMS" | LC_ALL=C sort >"$tmp/list"
diff -u "$tmp/expected" "$tmp/list"
while read -r digest path; do
    file=${path##*/}
    case "$path" in
        cpp/json.hpp) cp build/json.hpp "$pkg/$path" ;;
        crates/*.crate)
            from=("${CARGO_HOME:-$HOME/.cargo}"/registry/cache/*/"$file")
            cp "${from[0]}" "$pkg/$path" ;;
        debian/onednn_*|debian/sleef_*)
            name=${file%%_*}
            if [[ -n ${ANIMA_DEBIAN_SOURCES:-} && -f $ANIMA_DEBIAN_SOURCES/$file ]]; then
                cp "$ANIMA_DEBIAN_SOURCES/$file" "$pkg/$path"
            else
                curl -fsSL --retry 3 "https://deb.debian.org/debian/pool/main/${name:0:1}/$name/$file" -o "$pkg/$path"
            fi ;;
        *) echo "Unexpected source path: $path" >&2; exit 1 ;;
    esac
done < "$pkg/SHA256SUMS"
(cd "$pkg"; sha256sum --quiet -c SHA256SUMS)
(cd "$tmp"; zip -qXr Dependency-sources.zip dependency-sources)
unzip -tq "$tmp/Dependency-sources.zip"
mv "$tmp/Dependency-sources.zip" dist/
printf 'Created dist/Dependency-sources.zip\n'
