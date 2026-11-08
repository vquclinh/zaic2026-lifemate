"""Round 16, part 1 (CPU): the teacher jobs for the thoughts of an SFT mixture (lifemate/training/thoughts.py).

The mixture is read exactly as scripts/train_lora.py reads it (file[:weight], same sampling), once, so the rows that
get thoughts are the rows that are trained on; they are written to <out>/rows.jsonl with, per row, the message index
of each decision step and the key of its job. One job per distinct teacher prompt goes to <out>/jobs.jsonl.

    python scripts/thought_jobs.py --data runs/sft/gold_asr_seen.jsonl:2 runs/sft/gold_ref_seen.jsonl:1 ... \
        --out runs/round16/thoughts
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.actions import STOP, parse_action  # noqa: E402
from lifemate.io.catalog import ASK_TOOL  # noqa: E402
from lifemate.training.thoughts import decision_steps, job_key, teacher_messages  # noqa: E402


def read_tagged(specs: list[str], seed: int) -> list[tuple[str, dict]]:
    """(origin, row) of `file[:weight]` specs, sampled as lifemate/training/sequences.py read_mixture samples them;
    origin is the file name, so the reports can say where each job comes from (every SFT row has source "gold")."""
    rng = random.Random(seed)
    rows = []
    for spec in specs:
        path, w = spec, 1.0
        head, sep, tail = spec.rpartition(":")
        if sep and re.fullmatch(r"\d+(\.\d+)?", tail):
            path, w = head, float(tail)
        origin = Path(path).stem
        with open(path, encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]
        whole, part = int(w), w - int(w)
        rows += [(origin, r) for r in data * whole]
        if part > 0:
            rows += [(origin, r) for r in rng.sample(data, round(part * len(data)))]
    return rows


def step_kind(row: dict, index: int) -> str:
    a = parse_action(row["messages"][index].get("content") or "")
    return "stop" if a.kind == STOP else "ask" if a.name == ASK_TOOL else "internal" if a.kind == "internal" else "write"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help="JSONL files, each optionally file:weight")
    parser.add_argument("--seed", type=int, default=2026, help="the mixture seed (scripts/train_lora.py --seed)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_tagged(args.data, seed=args.seed)
    jobs: dict[str, dict] = {}
    kinds, sources, chars, n_steps, empty = Counter(), Counter(), 0, 0, 0
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for r, (origin, row) in enumerate(rows):
            steps = {}
            for index in decision_steps(row):
                teacher = teacher_messages(row, index)
                key = job_key(teacher)
                steps[str(index)] = key
                n_steps += 1
                if key not in jobs:
                    kind = step_kind(row, index)
                    jobs[key] = {"key": key, "kind": kind, "source": origin, "messages": teacher}
                    kinds[kind] += 1
                    sources[origin] += 1
                    chars += sum(len(m["content"]) for m in teacher)
            empty += not steps
            f.write(json.dumps({**row, "_row": r, "_origin": origin, "_steps": steps}, ensure_ascii=False) + "\n")
    with open(out / "jobs.jsonl", "w", encoding="utf-8") as f:
        for job in jobs.values():
            f.write(json.dumps(job, ensure_ascii=False) + "\n")
    report = {"rows": len(rows), "decision_steps": n_steps, "jobs": len(jobs), "by_kind": dict(kinds), "by_source": dict(sources),
              "prompt_chars": chars, "prompt_tokens_estimate": chars // 3,
              "rows_without_steps": empty}
    (out / "jobs_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
