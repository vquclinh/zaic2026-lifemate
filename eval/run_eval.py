"""Runs a system on a labelled split (usually the train dev ids) and writes the submission, per-sample scores, the
error taxonomy and a Markdown report.

    python eval/run_eval.py --data /content/data/train --config configs/system_a.yaml \
        --ids eval/splits/train_dev.txt --out result/eval/system_a_dev
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.config import load_config  # noqa: E402
from lifemate.io.dataset import Split  # noqa: E402
from lifemate.runtime.determinism import set_determinism  # noqa: E402
from lifemate.runtime.pipeline import run_split  # noqa: E402
from lifemate.scoring.evaluate import evaluate, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--asr-cache", default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    config = load_config(args.config, args.set + [f"runtime.log_dir={out / 'logs'}"])
    set_determinism(config.runtime.seed, config.runtime.batch_invariant)
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()] if args.ids else None
    lines = run_split(config, args.data, out / "submission.jsonl", ids, args.asr_cache or out / "transcripts.jsonl")
    split = Split.load(args.data)
    if split.has_labels:
        result = evaluate(split, lines, ids)
        write_report(result, out, f"{config.name} on {split.name}" + (f" ({Path(args.ids).stem})" if ids else ""))
        print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
