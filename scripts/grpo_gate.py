"""Round 9, step 0: is there anything for GRPO to learn from? (lifemate/training/grpo.py)

GRPO learns only from requests whose sampled answers score differently: when all answers to a request get the same
score, every advantage is zero. soup70 has memorised the real train requests (sft2 rollouts there: mean 0.98), so
before any training this counts, per candidate split, the requests where k sampled answers of soup70 (temperature 1,
scripts/rollouts.py --measure) disagree. The gate passes when at least --min-mixed requests are mixed in all.

The training pool is every request that was not perfect in all k answers (mixed ones, and all-wrong ones that may
become mixed with more samples): requests soup70 always gets right give GRPO nothing and only cost samples.

    python scripts/grpo_gate.py --rollouts runs/round9/gate_rollouts.jsonl --min-mixed 300 --out runs/round9/gate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.training.grpo import allowed_ids, gate_summary, read_rows, source_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--min-mixed", type=int, default=300)
    parser.add_argument("--allowed-ids", nargs="+", default=[str(ROOT / "eval/splits/train_fit_seen.txt")])
    parser.add_argument("--pool", default="not_perfect", choices=["not_perfect", "mixed"],
                        help="training pool: requests not perfect in all answers, or only those with mixed scores")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = read_rows(args.rollouts)
    allowed = allowed_ids(args.allowed_ids, ROOT / "eval/splits")
    outside = [r["id"] for r in rows if source_id(r) not in allowed]
    if outside:
        raise SystemExit(f"{len(outside)} answers are not from the training requests, e.g. {outside[:3]}")
    errors = sum(1 for r in rows if r.get("error"))
    summary = gate_summary([r for r in rows if not r.get("error")], args.pool)
    mixed = sum(s["mixed"] for s in summary.values())
    pool = sum(len(s["pool"]) for s in summary.values())
    passed = mixed >= args.min_mixed
    lines = ["# GRPO gate: sampled answers of the starting adapter", "",
             "| split | requests | answers | mean score | all perfect | all zero | mixed | pool |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['requests']} | {s['answers']} | {s['mean']:.4f} | {s['all_perfect']} | "
                     f"{s['all_zero']} | {s['mixed']} | {len(s['pool'])} |")
    lines += ["", f"answers that failed with an error (left out): {errors}",
              f"**mixed requests in all: {mixed} (gate: >= {args.min_mixed}) -> {'PASSED' if passed else 'FAILED'}**; "
              f"training pool {pool} requests"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "pool.json").write_text(json.dumps({"passed": passed, "mixed": mixed, "min_mixed": args.min_mixed,
                                               "splits": {n: s["pool"] for n, s in summary.items()},
                                               "summary": {n: {k: v for k, v in s.items() if k != "pool"}
                                                           for n, s in summary.items()}}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
