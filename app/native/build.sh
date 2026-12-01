#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: app/native/build.sh OUTPUT_LIB_DIR}
ndk=${ANDROID_NDK_ROOT:-"$root/.tools/android-ndk-r27d"}
sdk=${QAIRT_SDK_ROOT:-"$root/.tools/qairt/2.40.0.251030"}
lib="$sdk/lib/aarch64-android"
src="$root/app/native"
cxx="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
mkdir -p "$out"
"$cxx" -std=c++17 -O3 -Wall -Wextra -fPIC -fvisibility=hidden -shared -static-libstdc++ \
    -I"$sdk/include/QNN" -I"$sdk/examples/QNN/SampleApp/SampleApp/src" \
    "$src/engine.cpp" "$src/pixels.cpp" "$src/jni.cpp" -L"$lib" -lQnnDsp -lQnnSystem -llog \
    -Wl,-z,max-page-size=16384 -Wl,-soname,libnote20_detector.so -Wl,--strip-all -Wl,--no-undefined \
    -o "$out/libnote20_detector.so"
cp "$lib/libQnnDsp.so" "$lib/libQnnDspV66Stub.so" "$lib/libQnnSystem.so" \
    "$sdk/lib/hexagon-v66/unsigned/libQnnDspV66Skel.so" "$out/"
