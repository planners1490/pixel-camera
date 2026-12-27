#!/bin/bash
set -eu
# Run from the repository root with a local DNG replay fixture.
m=.lab/bin
d=.lab/work/host
u=app/src/main/cpp
mkdir -p "$m" "$d"
for t in optics stock kr spatial; do
 clang++ -O3 -std=c++17 tools/${t}_test.cpp -o "$m/$t-test"
 "$m/$t-test" > $d/$t.log
done
clang++ -O3 -std=c++17 -I"$u" -c "$u/grain_core.cpp" -o "$m/engine.o"
for t in hdr host; do
 clang++ -std=c++17 -O3 -I"$u" tools/${t}_test.cpp "$m/engine.o" -o "$m/$t-test"
done
"$m/hdr-test" > "$d/hdr.log" 2>&1
"$m/host-test" "${GRAIN_TEST_BMP:-.lab/resume-inputs/grainlab/pxl8pro_orig.bmp}" "$d" > "$d/host.log" 2>&1
clang++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fno-sanitize-recover=all -fsanitize=address,undefined tools/optics_test.cpp -o "$m/optics-asan"
"$m/optics-asan" > "$d/sanitizer.log" 2>&1
clang++ -O3 -std=c++17 -dynamiclib -I"$u" tools/calibration/dng.cpp "$u/grain_core.cpp" -o "$m/sensor.dylib"
clang++ -O3 -ffast-math -std=c++17 tools/optics_test.cpp -o "$m/optics-fast"
"$m/optics-fast" > "$d/optics-fast.log"
echo SUCCESS
