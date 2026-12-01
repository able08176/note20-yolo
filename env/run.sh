#!/usr/bin/env bash
# Run a QAIRT host command inside Ubuntu, using the project Miniforge environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
sdk="$root/.tools/qairt/2.40.0.251030"
py="$root/.tools/conda"
if [[ ! -x "$py/bin/python" || ! -x "$sdk/bin/x86_64-linux-clang/qairt-converter" ]]; then
    echo '먼저 env/setup.sh를 실행하세요.' >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    echo '사용법: env/run.sh COMMAND [ARG ...]' >&2
    exit 2
fi
workdir="$root"
case "$PWD/" in "$root/"*) workdir="$PWD" ;; esac
exec docker run --rm --network none --user "$(id -u):$(id -g)" \
    --volume "$root:$root" --volume "$root/.tools:$root/.tools:ro" --workdir "$workdir" \
    --env "QAIRT_SDK_ROOT=$sdk" --env "QNN_SDK_ROOT=$sdk" --env "SNPE_ROOT=$sdk" \
    --env "PYTHONPATH=$sdk/lib/python" --env "PYTHONNOUSERSITE=1" \
    --env "PATH=$py/bin:$sdk/bin/x86_64-linux-clang:/usr/local/bin:/usr/bin:/bin" \
    --env "LD_LIBRARY_PATH=$sdk/lib/x86_64-linux-clang:$py/lib" \
    --env "HOME=/tmp" note20-qairt:2.40 "$@"
