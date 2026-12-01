#!/usr/bin/env bash
# Rebuild YOLOX-Nano ONNX/FP32 DLC/DSP DLC using the pinned project runtimes.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
env/fetch-yolox.sh
if [[ ! -d results/yolox-nano-reference ]]; then
    .tools/yolox-python/bin/python models/reference.py
fi
out=${1:-build/yolox-port}
mkdir -p build/yolox-port "$out"
archive=build/yolox-port/coco128.zip
if [[ ! -f "$archive" ]]; then
    curl -fLsS --retry 2 -o "$archive.part" https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
    echo "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e  $archive.part" | sha256sum -c -
    mv "$archive.part" "$archive"
else
    echo "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e  $archive" | sha256sum -c -
fi
# ONNX and ORT come from the QAIRT environment; PyTorch and OpenCV from its sibling.
site=$("$root/.tools/conda/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
PYTHONPATH="$site" .tools/yolox-python/bin/python models/port/export.py --directory "$out"
.tools/conda/bin/python models/port/compare.py onnx "$out/yolox.onnx" "$out/onnx-check.json"
env/run.sh models/port/convert.sh "$out"
