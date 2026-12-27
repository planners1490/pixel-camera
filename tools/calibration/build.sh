#!/bin/sh
set -e
name=$1
root=${2:-app/src/main/cpp}
mkdir -p .lab/bin
clang++ -dynamiclib -std=c++17 -O3 -I"$root" tools/calibration/probe.cpp -o ".lab/bin/$name.dylib"
