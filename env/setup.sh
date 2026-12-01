#!/usr/bin/env bash
# Prepare the Linux x86-64 host from the project root or any working directory.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
version=2.40.0.251030
sdk=".tools/qairt/$version"
archive=".tools/qairt-$version.zip"
url="https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/$version/v$version.zip"
mkdir -p .tools/qairt

if [[ ! -f "$sdk/.setup-complete" ]]; then
    if [[ ! -f "$archive" ]]; then
        curl --fail --location --retry 2 --output "$archive.part" "$url"
        mv "$archive.part" "$archive"
    fi
    echo "423ab04883150ab6c18de01f2adf23829fa9e8602a5a6b573473e3516921a3b9  $archive" | sha256sum --check
    # Extraction is repeatable if an earlier run stopped part way through.
    unzip -oq "$archive" -d .tools
    test -x "$sdk/bin/x86_64-linux-clang/qairt-converter"
    test -f "$sdk/lib/hexagon-v66/unsigned/libQnnDspV66Skel.so"
    touch "$sdk/.setup-complete"
fi

if [[ ! -x .tools/platform-tools/adb ]]; then
    adb_zip=".tools/platform-tools.zip"
    adb_url="https://dl.google.com/android/repository/platform-tools_r37.0.3-linux.zip"
    if [[ ! -f "$adb_zip" ]]; then
        curl --fail --location --retry 2 --output "$adb_zip.part" "$adb_url"
        mv "$adb_zip.part" "$adb_zip"
    fi
    echo "214548146cadb2ca3508143d8a1d4be4c59de5bb837253e3ede89ed74cf450d1  $adb_zip" | sha256sum --check
    unzip -oq "$adb_zip" -d .tools
fi

if [[ ! -x .tools/conda/bin/python ]]; then
    CONDA_OVERRIDE_GLIBC=2.35 conda create --yes --prefix "$root/.tools/conda" \
        --override-channels -c conda-forge python=3.10 pip
fi
.tools/conda/bin/python -m pip install -r env/requirements.txt
docker build --tag note20-qairt:2.40 --file env/Dockerfile env
env/run.sh python --version
