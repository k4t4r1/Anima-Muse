#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in cargo g++ curl sha256sum dpkg-deb unzip; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See docs/BUILD.md" >&2; exit 1; }
done
bash native/runtime.sh
mkdir -p bin
json_sha=9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6
if ! echo "$json_sha  build/json.hpp" | sha256sum --status -c - 2>/dev/null; then
    header=$(mktemp build/.json-XXXXXXXX)
    trap 'rm -f -- "$header"' EXIT
    curl -fL --retry 3 https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp -o "$header"
    echo "$json_sha  $header" | sha256sum -c -
    mv "$header" build/json.hpp
fi
cargo build --locked --release --manifest-path tokenizer/Cargo.toml --target-dir tokenizer/target
install -m755 tokenizer/target/release/anima-tokens bin/anima-tokens
bash native/rebuild.sh
bash setup.sh --runtime-only
