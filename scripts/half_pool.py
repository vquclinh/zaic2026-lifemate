"""The GRPO pool of one half of the two-half swap (round 28, A3; scripts/real_halves.py).

Candidates: the real dev / unseen requests of the half and their copies (scripts/make_value_swap.py --real-half:
swapped names, renamed worlds). The starting adapter answered each k times (scripts/rollouts.py --measure, no rules);
GRPO learns only from requests whose answers score differently ("mixed"), so the pool is

- every mixed real request of the half, and
- the mixed copies, at most --copies-per-source per source request (the ones split nearest to half right first).

A row whose source request is outside the half stops the run. The report also gives, on the real requests, how often
at least one of the k answers is right: what choosing among sampled answers could reach at most.

    python scripts/half_pool.py --rollouts gate_real.jsonl gate_copies.jsonl --half a \
        --out pool_a.json --report pool_a.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from real_gain import tier  # noqa: E402

from lifemate.training.grpo import MEASURE_SPLITS, read_ids, real_half_ids  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def gated(rows: list[dict]) -> list[dict]:
    """One row per gated request: split, id, source, whether it is a copy, k, mean score, mixed, any answer right."""
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    source: dict[tuple[str, str], str] = {}
    for r in rows:
        if r.get("error"):
            continue
        s = r["score"]["score"] if isinstance(r["score"], dict) else r["score"]
        key = (r.get("split") or "?", r["id"])
        scores[key].append(float(s))
        source[key] = r.get("source_id") or r["id"]
    return [{"split": split, "id": sid, "source": source[(split, sid)], "copy": source[(split, sid)] != sid,
             "k": len(v), "mean": sum(v) / len(v), "mixed": max(v) - min(v) > 1e-9, "best": max(v)}
            for (split, sid), v in sorted(scores.items())]


def _order(c: dict) -> tuple[float, str]:
    return abs(c["mean"] - 0.5), hashlib.sha1(f"{c['split']}:{c['id']}".encode()).hexdigest()


def select(cands: list[dict], copies_per_source: int) -> list[dict]:
    pool = [c for c in cands if c["mixed"] and not c["copy"]]
    taken: dict[str, int] = defaultdict(int)
    for c in sorted((c for c in cands if c["mixed"] and c["copy"]), key=_order):
        if taken[c["source"]] < copies_per_source:
            taken[c["source"]] += 1
            pool.append(c)
    return pool


def report(half: str, cands: list[dict], pool: list[dict], dev: set[str]) -> list[str]:
    real = [c for c in cands if not c["copy"]]
    n = max(1, len(real))
    lines = [f"# GRPO pool of half {half}: {len(pool)} requests "
             f"({sum(not c['copy'] for c in pool)} real, {sum(c['copy'] for c in pool)} copies)", "",
             "| candidates | gated | answers each | mean score | all right | all wrong | mixed | in the pool |",
             "|---|---|---|---|---|---|---|---|"]
    names = [("real", real)] + [(s, [c for c in cands if c["copy"] and c["split"] == s])
                                for s in sorted({c["split"] for c in cands if c["copy"]})]
    for name, part in names:
        if part:
            lines.append(f"| {name} | {len(part)} | {part[0]['k']} | {sum(c['mean'] for c in part) / len(part):.3f} | "
                         f"{sum(c['mean'] >= 1.0 for c in part)} | {sum(c['best'] <= 0.0 for c in part)} | "
                         f"{sum(c['mixed'] for c in part)} | {sum(c in pool for c in part)} |")
    mixed = [c for c in real if c["mixed"]]
    lines += ["", f"- mixed real requests: {sum(c['id'] in dev for c in mixed)} dev, "
                  f"{sum(c['id'] not in dev for c in mixed)} unseen; {sum(tier(c['id']) == 'hard' for c in mixed)} of the "
                  f"hard tier, {sum(tier(c['id']) == 'easy' for c in mixed)} of the easy tier",
              f"- source requests in the pool: {len({c['source'] for c in pool})}",
              f"- real requests, sampled answers without rules: mean score {sum(c['mean'] for c in real) / n:.3f}; "
              f"at least one of the answers fully right {sum(c['best'] >= 1.0 for c in real) / n:.1%}; "
              f"the best answer's score on average {sum(c['best'] for c in real) / n:.3f}"]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True, help="gate rows (rollouts.py --measure)")
    parser.add_argument("--half", choices=("a", "b"), required=True)
    parser.add_argument("--copies-per-source", type=int, default=2)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    half = real_half_ids(args.half, ROOT / "eval/splits")
    measured = set().union(*(read_ids(ROOT / "eval/splits" / n) for n in MEASURE_SPLITS))
    rows = []
    for p in args.rollouts:
        rows += [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(r.get("measure") for r in rows), "the pool reads gate rows (rollouts.py --measure)"
    cands = [c for c in gated(rows) if c["source"] in half]
    outside = sorted({r.get("source_id") or r["id"] for r in rows} - measured)
    assert not outside, f"gate rows of requests that are neither dev nor unseen, e.g. {outside[:3]}"
    assert cands, f"no gate row of half {args.half}"
    pool = select(cands, args.copies_per_source)
    out: dict[str, list[str]] = defaultdict(list)
    for c in pool:
        out[c["split"]].append(c["id"])
    Path(args.out).write_text(json.dumps({k: sorted(v) for k, v in sorted(out.items())}, indent=1), encoding="utf-8")
    lines = report(args.half, cands, pool, read_ids(ROOT / "eval/splits" / MEASURE_SPLITS[0]))
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
