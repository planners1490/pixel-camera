#!/bin/bash
# Local, development only. Run after native.sh and activation of .lab/env.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
dir=.lab/work/host
mkdir -p "$dir" .lab/bin
cal=tools/calibration
run_test(){
    local name="$1"
    shift
    echo "$name $*"
    python "$cal/$name.py" "$@" >"$dir/$name.log" 2>&1 || { tail -20 "$dir/$name.log"; exit 1; }
}
bash "$cal/build.sh" base checkpoints/film-24/before/cpp
bash "$cal/build.sh" new
run_test stages
for name in strip silver_check visual_density precision camera_check stripe_check grain_check lamp_render scans; do
    run_test "$name"
done
run_test measure 13 17
run_test spectral_report dev
run_test light_check dev
run_test q60 dev
run_test usgs dev .14
run_test check_ir dev
run_test grain800 scans base new
run_test grain_covariance
run_test lamp_bench
PYTHONPATH="$cal" python -c 'from lamp_bench import simulate; simulate()' >> "$dir/lamp_bench.log"
run_test paired800 dev
echo 'Development complete'
