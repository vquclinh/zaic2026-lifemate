"""One table over several eval runs (eval/run_eval.py outputs): score, F1 without hash, hash accuracy, agent seconds
per sample (mean, 95th percentile, max, from the per-sample logs) and the points lost per error category.

With --base, each run is also compared with the base run sample by sample (same ids): the score difference, its 95%
paired bootstrap interval, and how many samples got better or worse. A switch is worth keeping when the interval is
above zero (or at least mostly above it) and its time cost fits the limit; a difference whose interval spans zero is
noise at this dev size.

    python eval/compare_runs.py runs/a_dev runs/ablation/* --base runs/a_dev --out runs/ablation/summary.md
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def seconds(run: Path) -> list[float]:
    out = []
    for path in sorted((run / "logs").glob("*.json")):
        try:
            trace = json.loads(path.read_text(encoding="utf-8")).get("trace") or {}
        except (OSError, json.JSONDecodeError):
            continue
        if "seconds" in trace:
            out.append(float(trace["seconds"]))
    return out


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(q * len(values)) - 1)]


def per_sample(run: Path) -> dict[str, float]:
    path = run / "scores.jsonl"
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: float(r["score"]) for r in rows}


def paired(base: dict[str, float], run: dict[str, float], n_boot: int = 10000, seed: int = 0) -> dict | None:
    ids = sorted(set(base) & set(run))
    if not ids:
        return None
    diffs = [run[i] - base[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"delta": sum(diffs) / len(diffs), "low": means[int(0.025 * n_boot)], "high": means[int(0.975 * n_boot) - 1],
            "better": sum(d > 0 for d in diffs), "worse": sum(d < 0 for d in diffs), "n": len(ids)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=None)
    parser.add_argument("--base", default=None, help="run to compare every other run with, sample by sample")
    args = parser.parse_args()
    runs = [Path(r) for r in args.runs if (Path(r) / "report.json").is_file()]
    reports = {r: json.loads((r / "report.json").read_text(encoding="utf-8")) for r in runs}
    categories = sorted({c for rep in reports.values() for c in rep["taxonomy"]} - {"ok"})
    base = per_sample(Path(args.base)) if args.base else {}
    extra = ["Δ vs base", "95% CI", "better / worse"] if base else []
    head = ["run", "score"] + extra + ["F1 no hash", "hash acc", "s mean", "s p95", "s max"] + categories
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run, rep in reports.items():
        s, t = rep["summary"], seconds(run)
        mean = sum(t) / len(t) if t else float("nan")
        cells = [run.name, f"{s['score']:.4f}"]
        if base:
            d = paired(base, per_sample(run))
            cells += [f"{d['delta']:+.4f}", f"[{d['low']:+.3f}, {d['high']:+.3f}]", f"{d['better']} / {d['worse']}"] \
                if d else ["", "", ""]
        cells += [f"{s['f1_no_hash']:.4f}", f"{s['hash_acc']:.4f}", f"{mean:.2f}",
                 f"{percentile(t, 0.95):.2f}", f"{max(t) if t else float('nan'):.2f}"]
        cells += [f"{rep['taxonomy'].get(c, {}).get('points_lost', 0.0):.2f}" for c in categories]
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
