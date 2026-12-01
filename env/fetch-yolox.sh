#!/usr/bin/env bash
# Fetch the reference model source and its demo image.
set -euo pipefail

cd "$(dirname "$0")/.."
commit=419778480ab6ec0590e5d3831b3afb3b46ab2aa3
archive=.tools/yolox-0.3.0.tar.gz
source_dir=.tools/YOLOX
mkdir -p .tools models
stage=$(mktemp -d .tools/yolox-stage.XXXXXX)
trap 'rm -rf -- "$stage"' EXIT

if [[ ! -f "$archive" ]]; then
    curl -fL --retry 2 -o "$stage/source.tar.gz" \
        "https://codeload.github.com/Megvii-BaseDetection/YOLOX/tar.gz/$commit"
    archive="$stage/source.tar.gz"
fi
echo "b85cfceda3538e3a00f6069192c89a1da7c1e39e77272a3d68d73e0841544fca  $archive" | sha256sum -c -
tar -xzf "$archive" -C "$stage"
if [[ ! -e "$source_dir" ]]; then
    mv -T "$stage/YOLOX-$commit" "$source_dir"
else
    # Verify upstream files while allowing local bytecode and demo output folders.
    (cd "$stage/YOLOX-$commit" && find . -type f -print0 | xargs -0 sha256sum) > "$stage/manifest"
    (cd "$source_dir" && sha256sum --quiet -c -) < "$stage/manifest"
fi
if [[ ! -f .tools/yolox-0.3.0.tar.gz ]]; then
    mv "$archive" .tools/yolox-0.3.0.tar.gz
fi
if [[ ! -e models/dog.jpg ]]; then
    cp "$source_dir/assets/dog.jpg" models/dog.jpg
fi
echo "5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866  models/dog.jpg" | sha256sum -c -

weights=models/yolox_nano.pth
if [[ ! -f "$weights" ]]; then
    curl -fL --retry 2 -o "$stage/yolox_nano.pth" \
        https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
    echo "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b  $stage/yolox_nano.pth" | sha256sum -c -
    mv "$stage/yolox_nano.pth" "$weights"
fi
echo "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b  $weights" | sha256sum -c -
