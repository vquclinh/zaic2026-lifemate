#!/usr/bin/env bash
# Runs the whole split mounted at $DATA_DIR and writes $OUT_FILE. Every sample gets a line, even on errors.
set -euo pipefail
DATA_DIR="${DATA_DIR:-/data}"
OUT_FILE="${OUT_FILE:-/result/submission.jsonl}"
CONFIG="${CONFIG:-/app/configs/system_a.yaml}"
ASR_MODEL="${ASR_MODEL:-/app/models/Qwen3-ASR-0.6B-hf}"
LLM_MODEL="${LLM_MODEL:-/app/models/Qwen3.5-4B}"

cd /app
python -m lifemate.runtime.predict \
    --data "$DATA_DIR" \
    --out "$OUT_FILE" \
    --config "$CONFIG" \
    --set "asr.args.model=$ASR_MODEL" "llm.args.model=$LLM_MODEL" "runtime.log_dir=$(dirname "$OUT_FILE")/logs" \
    "$@"
