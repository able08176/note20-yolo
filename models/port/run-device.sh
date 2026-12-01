#!/usr/bin/env bash
# Usage: run-device.sh {cpu|dsp} MODEL.dlc RAW-DIR/LIST.txt RESULT-DIR [REPEATS]
set -euo pipefail
backend=${1:?cpu or dsp}; dlc=${2:?model}; list=${3:?input list}; destination=${4:?new result directory}
repeats=${5:-}; root=$(cd "$(dirname "$0")/../.." && pwd)
sdk=${QAIRT_SDK_ROOT:-"$root/.tools/qairt/2.40.0.251030"}
adb=${ADB:-"$root/.tools/platform-tools/adb"}
bin="$sdk/bin/aarch64-android"; lib="$sdk/lib/aarch64-android"
files=("$bin/qnn-net-run" "$lib/libQnnModelDlc.so" "$lib/libQnnSystem.so")
case "$backend" in
  cpu) be=libQnnCpu.so;;
  dsp) be=libQnnDsp.so; files+=("$lib/libQnnDspV66Stub.so" "$sdk/lib/hexagon-v66/unsigned/libQnnDspV66Skel.so");;
  *) exit 2;;
esac
files+=("$lib/$be")
data=$(dirname "$list")
while IFS= read -r name; do
  [[ $name =~ ^[[:alnum:]_.-]+\.raw$ ]] || { echo "Expected a raw basename per line"; exit 2; }
  files+=("$data/$name")
done < "$list"
extra=""
if [[ -n $repeats ]]; then
  [[ $repeats =~ ^[1-9][0-9]*$ ]] || exit 2
  extra="--num_inferences $repeats --keep_num_outputs 1"
fi
[[ ! -e $destination ]] || { echo "Result path exists: $destination"; exit 2; }
mkdir -p "$destination"
sha256sum "$dlc" > "$destination/model.sha256"
sha256sum "$list" > "$destination/inputs.sha256"
remote=$("$adb" shell mktemp -d /data/local/tmp/note20-yolox.XXXXXX | tr -d '\r')
[[ $remote =~ ^/data/local/tmp/note20-yolox\.[[:alnum:]]{6}$ ]] || exit 1
trap '"$adb" shell rm -rf "$remote" >/dev/null' EXIT
"$adb" push "${files[@]}" "$remote/" >"$destination/push.log" 2>&1
"$adb" push "$dlc" "$remote/model.dlc" >>"$destination/push.log" 2>&1
"$adb" push "$list" "$remote/inputs.txt" >>"$destination/push.log" 2>&1
"$adb" shell chmod 755 "$remote/qnn-net-run"
cmd="cd $remote && export LD_LIBRARY_PATH=$remote:/vendor/lib64 && export ADSP_LIBRARY_PATH='$remote;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp' && ./qnn-net-run --backend ./$be --model ./libQnnModelDlc.so --dlc_path model.dlc --input_list inputs.txt --output_dir out --perf_profile sustained_high_performance --profiling_level basic $extra"
echo "$cmd" > "$destination/command.txt"
"$adb" shell "$cmd" >"$destination/run.log" 2>&1 || { tail -40 "$destination/run.log"; exit 1; }
"$adb" pull "$remote/out/." "$destination" >"$destination/pull.log" 2>&1
