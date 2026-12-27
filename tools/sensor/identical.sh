#!/bin/bash
# Verify every 2.5.1 rendering against the corresponding 2.5 JPEG,
# without overwriting any of the original files.
set -euo pipefail
test "$ANDROID_SERIAL" = emulator-5572
test "$(adb shell getprop ro.kernel.qemu |tr -d '\r')" = 1
d=checkpoints/film-25
v=$d/validation
p=.lab/work/next/replay
adb shell dumpsys package app.grain.camera |grep -m1 'versionName=2.5.1'
for dataset in s7edge p10lite s9 pxl7pro pxl8pro;do
 for mode in sensor standard;do
    folder=android-p3
    [[ "$mode" == sensor ]] || folder=standard-p3
    adb shell am instrument -w -r -e set "$dataset" -e stocks 0312 -e mode "$mode" app.grain.lab/app.grain.lab.Replay |tee "$p/251-$dataset-$mode.txt"
    adb logcat -d -s GrainReplay:I Grain:I AndroidRuntime:E > "$v/replay251.log"
    grep -q "PASS $dataset 0312" "$p/251-$dataset-$mode.txt" || { tail -14 "$v/replay251.log"; exit 1; }
    for k in 0 3 1 2;do
       f="$dataset-$k.jpg"
       before=$(shasum -a 256 "$d/$folder/$f"|cut -d ' ' -f1)
       actual=$(adb exec-out run-as app.grain.camera sha256sum "files/lab-$f"|cut -d ' ' -f1)
       echo "$actual  $folder/$f"
       test "$actual" = "$before"
    done
 done
done
echo "40/40 byte-identical"
