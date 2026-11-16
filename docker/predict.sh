#!/usr/bin/env bash
# Organisers' run command: docker run --gpus '"device=0"' -v <data>:/data:ro -v <result>:/result <image> /bin/bash /code/predict.sh
# Input: the split under /data. Output: /result/submission.jsonl (the folder is created when missing).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # /code in the image
echo "output will be saved in ${OUT_FILE:-/result/submission.jsonl}"
python3 "$HERE/predict.py" "$@"
