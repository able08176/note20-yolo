#!/usr/bin/env bash
# Build and sign the standalone debug APK for the attached Note20.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
model=${1:-build/yolox-port/dsp.dlc}
if [[ ! -s "$model" ]]; then
    echo "Missing quantized detector: $model" >&2
    exit 1
fi
export JAVA_HOME="$root/.tools/jdk17"
export PATH="$JAVA_HOME/bin:$PATH"
tools="$root/.tools/android-build-tools-34"
platform="$root/.tools/android-platform-33/android.jar"
mkdir -p build/android
stage=$(mktemp -d "$root/build/android/package.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage"/{classes,assets,dex,lib/arm64-v8a}
cp "$model" "$stage/assets/detector.dlc"
mkdir -p "$stage/assets/licenses"
cp licenses/* THIRD_PARTY_NOTICES.md "$stage/assets/licenses/"

# The fixture uses exactly the same JPEG decoder and BGR bytes as the gold run.
.tools/yolox-python/bin/python - "$stage/assets" <<'PY'
import ast
from pathlib import Path
import sys
import cv2
assets = Path(sys.argv[1])
image = cv2.imread("models/dog.jpg")
assert image.shape == (576, 768, 3)
image.tofile(assets / "dog.bgr")
tree = ast.parse(Path(".tools/YOLOX/yolox/data/datasets/coco_classes.py").read_text())
names = next(ast.literal_eval(node.value) for node in tree.body
             if isinstance(node, ast.Assign) and node.targets[0].id == "COCO_CLASSES")
assert len(names) == 80
(assets / "classes.txt").write_text("\n".join(names) + "\n")
PY
app/native/build.sh "$stage/lib/arm64-v8a"
javac -encoding UTF-8 -source 8 -target 8 -bootclasspath "$platform:$tools/core-lambda-stubs.jar" \
    -d "$stage/classes" app/src/org/note20/yolo/*.java
jar cf "$stage/classes.jar" -C "$stage/classes" .
"$tools/d8" --lib "$platform" --min-api 29 --output "$stage/dex" "$stage/classes.jar"
"$tools/aapt2" link -I "$platform" --manifest app/AndroidManifest.xml \
    -A "$stage/assets" -o "$stage/base.apk"
python3 - "$stage" <<'PY'
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
stage = Path(sys.argv[1])
with ZipFile(stage / "base.apk", "a", compression=ZIP_DEFLATED, compresslevel=3) as apk:
    apk.write(stage / "dex/classes.dex", "classes.dex")
    for library in sorted((stage / "lib/arm64-v8a").glob("*.so")):
        apk.write(library, library.relative_to(stage))
PY
"$tools/zipalign" -f -p 4 "$stage/base.apk" "$stage/aligned.apk"
key=".tools/note20-debug.p12"
if [[ ! -s "$key" ]]; then
    keytool -genkeypair -keystore "$key" -storetype PKCS12 -alias note20debug -dname "CN=Note20 YOLO Debug" \
        -keyalg RSA -keysize 2048 -validity 3650 -storepass android -keypass android -noprompt
fi
"$tools/apksigner" sign --ks "$key" --ks-pass pass:android --v4-signing-enabled false \
    --out "$stage/note20-yolo.apk" "$stage/aligned.apk"
"$tools/apksigner" verify "$stage/note20-yolo.apk"
mv "$stage/note20-yolo.apk" build/android/note20-yolo.apk
sha256sum "$model" build/android/note20-yolo.apk
