#!/usr/bin/env bash
# Runs the whole split mounted at $DATA_DIR and writes $OUT_FILE. Every sample gets a line, even on errors.
# configs/system_final.yaml already names the models, the adapter and the rules; ASR_MODEL / LLM_MODEL override them.
set -euo pipefail
DATA_DIR="${DATA_DIR:-/data}"
OUT_FILE="${OUT_FILE:-/result/submission.jsonl}"
CONFIG="${CONFIG:-/app/configs/system_final.yaml}"
SETS=("runtime.log_dir=$(dirname "$OUT_FILE")/logs")
[[ -n "${ASR_MODEL:-}" ]] && SETS+=("asr.args.model=$ASR_MODEL")
[[ -n "${LLM_MODEL:-}" ]] && SETS+=("llm.args.model=$LLM_MODEL")

cd /app
python -m lifemate.runtime.predict \
    --data "$DATA_DIR" \
    --out "$OUT_FILE" \
    --config "$CONFIG" \
    --set "${SETS[@]}" \
    "$@"
