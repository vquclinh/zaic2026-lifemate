"""Seconds per sample of a run (notebook 04): speech recognition from the transcripts cache (`seconds`, written by
pipeline.run_asr), the agent from the per-sample logs (`trace.seconds`) and their sum, with the median, the 95th
percentile, the maximum and the samples above 25 s and 30 s (the limit per sample, recognition included).

Only samples recognised in this run count for the recognition time: a cache reused from an earlier run carries the
seconds of the GPU that made it.

    python eval/timing.py --cache runs/timing/transcripts.jsonl --logs runs/timing/logs --out runs/timing/timing.md
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def read_asr(cache: Path) -> dict[str, float]:
    out = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = float(row.get("seconds") or 0.0)
    return out


def read_agent(logs: Path) -> dict[str, float]:
    out = {}
    for path in sorted(logs.glob("*.json")):
        try:
            trace = json.loads(path.read_text(encoding="utf-8")).get("trace") or {}
        except (OSError, json.JSONDecodeError):
            continue
        if "seconds" in trace:
            out[path.stem] = float(trace["seconds"])
    return out


def row(name: str, values: list[float]) -> str:
    return (f"| {name} | {len(values)} | {percentile(values, 0.5):.2f} | {percentile(values, 0.95):.2f} | "
            f"{max(values, default=float('nan')):.2f} | {sum(v > 25 for v in values)} | {sum(v > 30 for v in values)} |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, help="transcripts cache written by this run")
    parser.add_argument("--logs", required=True, help="runtime.log_dir of this run")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    asr, agent = read_asr(Path(args.cache)), read_agent(Path(args.logs))
    ids = sorted(set(asr) & set(agent))
    total = [asr[i] + agent[i] for i in ids]
    lines = ["| part | samples | p50 s | p95 s | max s | > 25 s | > 30 s |", "|---|---|---|---|---|---|---|",
             row("recognition", [asr[i] for i in ids]), row("agent", [agent[i] for i in ids]), row("total", total)]
    slowest = sorted(ids, key=lambda i: -(asr[i] + agent[i]))[:5]
    lines += ["", "slowest: " + ", ".join(f"{i} ({asr[i]:.1f} + {agent[i]:.1f} s)" for i in slowest)]
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
