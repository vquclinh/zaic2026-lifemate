"""Splits train into a fit part and a held-out dev part (15 %, stratified, fixed seed).

Strata: answer type (no call / ask / calls) x history (none / some) x number of gold calls (1, 2, 3+), so that the
dev set has the same mix of the hard cases as train. The dev ids are written to eval/splits/train_dev.txt and the
rest to eval/splits/train_fit.txt. No synthetic sample generated from a dev sample may be used for training.

    python eval/build_dev_split.py --data /path/to/train
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.catalog import ASK_TOOL  # noqa: E402
from lifemate.io.dataset import Split  # noqa: E402


def stratum(sample: dict) -> tuple:
    calls = sample["label"]["tool_calls"]
    kind = "empty" if not calls else ("ask" if any(c["name"] == ASK_TOOL for c in calls) else "calls")
    history = "hist" if sample.get("history") else "nohist"
    size = "0" if not calls else ("1" if len(calls) == 1 else ("2" if len(calls) == 2 else "3+"))
    return kind, history, size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "splits"))
    args = parser.parse_args()

    split = Split.load(args.data)
    groups = defaultdict(list)
    for s in split.samples:
        groups[stratum(s)].append(s["id"])
    rng = random.Random(args.seed)
    dev = []
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        dev += ids[:round(len(ids) * args.fraction)]
    dev_set = set(dev)
    fit = [s["id"] for s in split.samples if s["id"] not in dev_set]
    dev = [s["id"] for s in split.samples if s["id"] in dev_set]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_dev.txt").write_text("\n".join(dev) + "\n", encoding="utf-8")
    (out / "train_fit.txt").write_text("\n".join(fit) + "\n", encoding="utf-8")
    print(f"dev {len(dev)} / fit {len(fit)} over {len(groups)} strata")
    for key in sorted(groups):
        print(" ", key, len(groups[key]), "->", sum(i in dev_set for i in groups[key]))


if __name__ == "__main__":
    main()
