#!/bin/bash
set -eu
test "$ANDROID_SERIAL" = emulator-5572
test "$(adb shell getprop ro.kernel.qemu |tr -d '\r')" = 1
p=.lab/work/next/replay
d=checkpoints/film-25
v=$d/validation
mkdir -p "$p/results" "$d/standard-p3" "$d/android-p3" "$v"
for arg in "$@";do
 mode=${arg%/*}
 dataset=${arg#*/}
 case "$dataset" in
   small|native) files="0.rgba 3.rgba 1.rgba 2.rgba bayer nir preview"; folder=$p/results; [[ "$mode" = sensor ]];;
   p10lite|s9|s7edge|pxl7pro|pxl8pro) files="0.jpg 3.jpg 1.jpg 2.jpg"
     if [[ "$mode" = sensor ]];then folder=$d/android-p3; else test "$mode" = standard; folder=$d/standard-p3;fi;;
   *) exit 2;;
 esac
 echo "develop $dataset $mode"
 adb shell am instrument -w -r -e set "$dataset" -e stocks 0312 -e mode "$mode" app.grain.lab/app.grain.lab.Replay |tee "$p/$dataset-$mode.txt"
 adb logcat -d -s GrainReplay:I Grain:I AndroidRuntime:E > "$v/arm64.log"
 grep -q "PASS $dataset 0312" "$p/$dataset-$mode.txt" || { tail -14 "$v/arm64.log"; exit 1; }
 for token in $files;do
    adb exec-out run-as app.grain.camera cat "files/lab-$dataset-$token" > "$folder/$dataset-$token"
    test -s "$folder/$dataset-$token"
 done
 echo "read $dataset $mode"
done
