"""Gain of a model over a base on the real labelled requests, pooled and by tier (round 27).

dev (232) and unseen (142) are the only real requests with gold that no adapter was trained on. They are pooled by
request (374): a set mean would weigh an unseen request 1.6 times a dev one. The organisers' requests come in batches
by id: the ones below 500 are templated (the system gets about 96% of them right), the ones from 500 on are the hard
kinds (long, several apps, references to earlier turns: about 74%), so the gain is also given on each tier. The hard
tier is the number that says something about the public and private tests; the easy tier only shows harm.

    python eval/real_gain.py --base runs/r24_dev runs/r24_unseen --new runs/x_dev runs/x_unseen
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HARD_FROM = 500   # first id of the hard batches of the organisers' requests


def scores(run: str | Path) -> dict[str, float]:
    out = {}
    for line in (Path(run) / "scores.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = float(row["score"])
    return out


def tier(sample_id: str) -> str:
    return "hard" if int(sample_id.rsplit("_", 1)[1]) >= HARD_FROM else "easy"


def pooled(runs: list[str | Path]) -> dict[str, float]:
    out: dict[str, float] = {}
    for run in runs:
        part = scores(run)
        assert not set(part) & set(out), f"{run}: an id is in two runs"
        out.update(part)
    return out


def gain(base: dict[str, float], new: dict[str, float]) -> dict:
    """Points gained (score x 100, mean over requests) on all, hard and easy requests, with better / worse counts."""
    assert set(base) == set(new), "the runs answer different requests"
    out = {}
    for name, ids in (("all", sorted(base)), ("hard", [i for i in sorted(base) if tier(i) == "hard"]),
                      ("easy", [i for i in sorted(base) if tier(i) == "easy"])):
        diffs = [new[i] - base[i] for i in ids]
        n = len(diffs)
        mean = sum(diffs) / n if n else 0.0
        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
        out[name] = {"n": n, "base": 100 * sum(base[i] for i in ids) / max(1, n), "new": 100 * sum(new[i] for i in ids) / max(1, n),
                     "gain": 100 * mean, "half_ci": 100 * 1.96 * sd / math.sqrt(n) if n else 0.0,
                     "better": sum(d > 1e-9 for d in diffs), "worse": sum(d < -1e-9 for d in diffs)}
    return out


def line(name: str, g: dict) -> str:
    """One markdown row: all, then hard, then easy (gain, its 95% half interval, better / worse)."""
    cell = lambda t: f"{g[t]['new']:.2f} ({g[t]['gain']:+.2f} +-{g[t]['half_ci']:.2f}, {g[t]['better']}/{g[t]['worse']})"
    return f"| {name} | {cell('all')} | {cell('hard')} | {cell('easy')} |"


HEADER = ["| model | all real (gain +-95%, better/worse) | hard tier | easy tier |", "|---|---|---|---|"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", nargs="+", required=True, help="the base model's runs (dev, unseen)")
    parser.add_argument("--new", nargs="+", required=True, help="the other model's runs, same sets")
    parser.add_argument("--name", default="new")
    args = parser.parse_args()
    g = gain(pooled(args.base), pooled(args.new))
    print("\n".join(HEADER + [line(args.name, g)]))


if __name__ == "__main__":
    main()
