"""Scoring entry point of the image (organisers' Docker guide): `bash /code/predict.sh` runs this file.

It finds the split mounted at /data (/data/private_test/... or the split folder itself), runs the final system of
configs/system_final.yaml (every setting is fixed there, nothing is read from the command line by default) and
writes /result/submission.jsonl with one line per sample: id, tool_calls, state_hash and time (ms, from reading the
sample's audio to its answer). The model load times and the predict times are printed on stdout.

DATA_DIR, OUT_FILE and CONFIG may point elsewhere for a local check; extra arguments go to lifemate.runtime.predict.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE if (HERE / "lifemate").is_dir() else HERE.parent  # /code in the image, the repository root outside it
sys.path.insert(0, str(CODE))

from lifemate.runtime.predict import main  # noqa: E402

if __name__ == "__main__":
    out = os.environ.get("OUT_FILE", "/result/submission.jsonl")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    main(["--data", os.environ.get("DATA_DIR", "/data"),
          "--out", out,
          "--config", os.environ.get("CONFIG", str(CODE / "configs" / "system_final.yaml")),
          "--set", f"runtime.log_dir={Path(out).parent / 'logs'}",  # one JSON trace per sample, next to the output
          *sys.argv[1:]])
