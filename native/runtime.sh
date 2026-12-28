#!/usr/bin/env bash
# Shared bootstrap for the source tree and the prebuilt release.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build

fetch() {
    local name=$1 url=$2 digest=$3 path="$stage/$1"
    if [[ -n ${ANIMA_PACKAGES:-} && -f "$ANIMA_PACKAGES/$name" ]]; then
        ln -s "$(realpath "$ANIMA_PACKAGES/$name")" "$path"
    else
        curl -fL --retry 3 "$url" -o "$path"
    fi
    echo "$digest  $path" | sha256sum -c -
}
if ! sha256sum --status -c native/runtime.sha256 2>/dev/null; then
    stage=$(mktemp -d build/.install-XXXXXXXX)
    trap 'rm -rf -- "$stage"' EXIT
    fetch mkl.whl https://files.pythonhosted.org/packages/dc/51/3447e212ae3b09f3da7f0ae1b834aa452b8114cfffbb7a8f702715cb3706/mkl-2026.2.0-py2.py3-none-manylinux_2_28_x86_64.whl eaab1875ce9f47ab3c66d5632cef06baf768c05781f2f28847bdbc4343500ed7
    fetch runtime.deb https://deb.debian.org/debian/pool/main/o/onednn/libdnnl3.6_3.7.2+ds-2_amd64.deb 92cd85c52b74a33101e80bdbe0a2bf4b9aedd8a348688da5aae76fa7b7ba5738
    fetch sleef.deb https://deb.debian.org/debian/pool/main/s/sleef/libsleef3_3.6.1-3_amd64.deb 1b28e503085fa3dd7e0bccc89888e49a576c8b549e31e45e7f1b0ad9aaf37160
    mkdir -p "$stage/build" "$stage/notices"
    unzip -qj "$stage/mkl.whl" '*/libmkl_'{core,gnu_thread,intel_lp64,def,mc3,avx2,avx512,avx10}'*.so.3' '*/libmkl_vml_*.so.3' -d "$stage/build"
    unzip -qj "$stage/mkl.whl" '*/LICENSE.txt' '*/licensing/*.txt' -d "$stage/notices"
    for name in runtime sleef; do
        dpkg-deb -x "$stage/$name.deb" "$stage/$name"
        if [[ $name == runtime ]]; then lib=libdnnl.so.3.6; else lib=libsleef.so.3; fi
        cp -L "$stage/$name/usr/lib/x86_64-linux-gnu/$lib" "$stage/build/"
        cp "$stage/$name"/usr/share/doc/*/copyright "$stage/notices/$name.txt"
    done
    (cd "$stage"; sha256sum --quiet -c ../../native/runtime.sha256)
    mv -f "$stage"/build/*.so.* build/
    mkdir -p build/notices
    mv -f "$stage"/notices/* build/notices/
fi
