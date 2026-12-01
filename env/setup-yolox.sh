#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .tools/conda/bin/python ]]; then
    echo '먼저 env/setup.sh로 프로젝트 Miniforge 환경을 준비하세요.' >&2
    exit 1
fi
if [[ ! -x .tools/yolox-python/bin/python ]]; then
    .tools/conda/bin/python -m venv .tools/yolox-python
fi
.tools/yolox-python/bin/python -m pip install -r env/yolox-requirements.txt
.tools/yolox-python/bin/python -m pip check
