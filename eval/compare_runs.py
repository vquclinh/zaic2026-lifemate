"""One table over several eval runs (eval/run_eval.py outputs): score, F1 without hash, hash accuracy, agent seconds
per sample (mean, 95th percentile, max, from the per-sample logs) and the points lost per error category.

    python eval/compare_runs.py runs/a_dev runs/ablation/* --out runs/ablation/summary.md
"""
from __future__ import annotations

import argparse
import json
import math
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    runs = [Path(r) for r in args.runs if (Path(r) / "report.json").is_file()]
    reports = {r: json.loads((r / "report.json").read_text(encoding="utf-8")) for r in runs}
    categories = sorted({c for rep in reports.values() for c in rep["taxonomy"]} - {"ok"})
    head = ["run", "score", "F1 no hash", "hash acc", "s mean", "s p95", "s max"] + categories
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run, rep in reports.items():
        s, t = rep["summary"], seconds(run)
        mean = sum(t) / len(t) if t else float("nan")
        cells = [run.name, f"{s['score']:.4f}", f"{s['f1_no_hash']:.4f}", f"{s['hash_acc']:.4f}", f"{mean:.2f}",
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
