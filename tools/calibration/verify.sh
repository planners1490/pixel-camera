#!/bin/bash
# Run from the original project root with the research environment activated.
# A completed group is never re-scored by this runner.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=.lab/work/verify
mkdir -p "$d"
shasum -a 256 -c checkpoints/film-24/locked.sha256 > "$d/verify-${1}.txt"
run_check(){
    local id="$1"
    shift
    if test -f "$d/$id.passed"; then echo "Completed earlier $id"; return; fi
    echo "$id $*"
    python "tools/calibration/$id.py" "$@" >"$d/$id.log" 2>&1 || { tail -20 "$d/$id.log"; exit 1; }
    date -u +"%FT%TZ" > "$d/$id.passed"
}
case "$1" in
    lab)
        for m in gold register measure blocks goldproof; do run_check "$m" 18; done
        run_check check_ir final
        run_check usgs final .14
        for m in q60 spectral_report light_check; do run_check "$m" final; done
        ;;
    charts) run_check paired800 final ;;
    night) run_check night800 final ;;
    *) echo 'Expected lab, charts or night'; exit 1 ;;
esac
echo "Completed $1"
