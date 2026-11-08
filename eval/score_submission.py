"""Scores an existing submission file on a labelled split (replaying the calls, as the organisers do).

    python eval/score_submission.py --data /content/data/train --submission result/submission.jsonl [--ids ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.scoring.evaluate import evaluate, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--out", default=None, help="folder for scores.jsonl / report.md (default: next to the file)")
    args = parser.parse_args()
    split = Split.load(args.data)
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()] if args.ids else None
    result = evaluate(split, read_jsonl(args.submission), ids)
    out = Path(args.out) if args.out else Path(args.submission).parent / "score"
    write_report(result, out, f"{Path(args.submission).name} on {split.name}")
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
