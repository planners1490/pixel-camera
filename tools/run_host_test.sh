#!/bin/bash
# Mac self-check of the C++ core: ./tools/run_host_test.sh [photo] (outputs land in $OUT, default /tmp/grain-ht)
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/grain-ht}; mkdir -p "$OUT"
SRC=${1:-/System/Library/Wallpapers/.default/DefaultAerial.jpg}
sips -s format bmp -c 2160 4080 "$SRC" --out "$OUT/in.bmp" >/dev/null
clang++ -std=c++17 -O3 -ffast-math -o "$OUT/host_test" tools/host_test.cpp app/src/main/cpp/grain_core.cpp
"$OUT/host_test" "$OUT/in.bmp" "$OUT"
