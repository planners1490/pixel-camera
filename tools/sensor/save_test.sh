#!/bin/bash
set -euo pipefail
test "$ANDROID_SERIAL" = emulator-5572
test "$(adb shell getprop ro.kernel.qemu|tr -d '\r')" = 1
d=checkpoints/film-25
p=.lab/work/next
kind=$1
shift
case "$kind" in
 tif) folder=Download;;
 dng) folder=Pictures;;
 *) exit 2;;
esac
adb shell pm grant app.grain.camera android.permission.CAMERA
adb shell am start -n app.grain.camera/.MainActivity
sleep 6
function capture_pair(){
 local k="$1" offset="$2" n=0 name="" selected="" start
 adb shell input tap "$offset" 1740
 sleep 2
 adb exec-out screencap -p > "$d/device/$kind-before-$k.png"
 start=$(adb shell date +%s|tr -d '\r')
 echo "shutter $k after $start"
 adb shell input tap 540 2195
 for i in {1..40};do
    sleep 2
    selected=$(adb shell "ls -ln /sdcard/$folder/Grain/*.$kind 2>/dev/null || true"|tr -d '\r'|awk -v start="$start" '$5>1024 {f=$NF; sub(/^.*GRAIN_/,"",f); sub(/\.[a-z]+$/,"",f); if (f+0 >= start*1000) print $NF}'|tail -1)
    if [[ "$selected" = /sdcard/"$folder"/Grain/GRAIN_*."$kind" ]];then
        name=${selected##*/}
        name=${name%.*}
        sleep 3
        adb pull "$selected" "$p/$kind-$k.$kind"
        adb pull "/sdcard/Pictures/Grain/$name.jpg" "$d/device/$kind-$k.jpg"
        [[ -s "$p/$kind-$k.$kind" && -s "$d/device/$kind-$k.jpg" ]] && n=1
        if [[ "$n" = 1 ]]; then break; fi
    fi
 done
 adb exec-out screencap -p > "$d/device/$kind-after-$k.png"
 adb logcat -d -s Grain:I AndroidRuntime:E |grep -E 'stored JPEG|native process|develop stock|not saved|exception|Exception'|tail -5
 test "$n" = 1
}
for x in "$@";do capture_pair "${x%:*}" "${x#*:}";done
adb shell am force-stop app.grain.camera
