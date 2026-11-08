"""Round 16, part 3 (CPU): write the teacher's thoughts into the mixture rows of scripts/thought_jobs.py and keep a
helper only when running it gives a value of the action (lifemate/training/thoughts.py verify_helper).

    python scripts/apply_thoughts.py --dir runs/round16/thoughts --out runs/sft/mix_thought.jsonl

Writes the SFT file (train it with weight 1: it already is the sampled mixture) and <dir>/apply_report.md (coverage,
helpers proposed / verified, thought length) plus <dir>/samples.md (60 random decision steps to read by hand).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.actions import parse_action  # noqa: E402
from lifemate.training.thoughts import drop_filler, english_enough, inject, now_of, verify_helper  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="the --out folder of scripts/thought_jobs.py")
    parser.add_argument("--teacher", default=None, help="teacher answers (default <dir>/teacher.jsonl)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--drop", default=None,
                        help="keys of answers not to use, one per line (scripts/audit_thoughts.py <out>_drop.txt)")
    parser.add_argument("--control", default=None,
                        help="also write the very same rows without thoughts (the control adapter: same data, same "
                             "recipe, so the difference of the two adapters is the effect of the thoughts alone)")
    args = parser.parse_args()

    d = Path(args.dir)
    control = open(args.control, "w", encoding="utf-8") if args.control else None
    answers = {}
    dropped = {}   # key -> flags of scripts/audit_thoughts.py
    if args.drop:
        for line in Path(args.drop).read_text(encoding="utf-8").splitlines():
            if line.strip():
                key, _, flags = line.partition("\t")
                dropped[key] = [f for f in flags.split("; ") if f]
    for line in Path(args.teacher or d / "teacher.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            a = json.loads(line)
            # the filters of thoughts.py parse_teacher again, so a filter improved after the teacher run still applies
            if a["key"] in dropped:
                numeric = dropped[a["key"]] and all(f.startswith(("number", "time")) for f in dropped[a["key"]])
                if not (numeric and a.get("helper")):
                    continue
                a = {**a, "_numeric_flag": True}   # kept only if its helper is verified (below)
            thought = drop_filler(a.get("thought") or "")
            if thought and english_enough(thought):
                answers[a["key"]] = {**a, "thought": thought}
    stats = Counter()
    lengths = []
    shown = []
    with open(args.out, "w", encoding="utf-8") as f:
        for line in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            steps = row.pop("_steps")
            row.pop("_row", None)
            row.pop("_origin", None)
            if control:
                control.write(json.dumps(row, ensure_ascii=False) + "\n")
            now = now_of(row)
            notes = {}
            for index, key in steps.items():
                index = int(index)
                stats["steps"] += 1
                answer = answers.get(key)
                if answer is None:
                    stats["dropped by the audit" if key in dropped else "no_answer"] += 1
                    continue
                helper = None
                if answer.get("helper"):
                    stats["helper_proposed"] += 1
                    action = parse_action(row["messages"][index]["content"])
                    checked = verify_helper(answer["helper"], action.arguments, now)
                    if not checked and answer.get("_numeric_flag"):
                        stats["dropped by the audit"] += 1
                        stats["helper_proposed"] -= 1
                        continue
                    if not checked:
                        # the teacher computed a value the action does not have: its thought holds the same wrong
                        # arithmetic, so the step gets no thought at all
                        stats["helper_failed_dropped"] += 1
                        continue
                    helper = {"name": answer["helper"]["name"], **checked}
                    stats["helper_verified"] += 1
                notes[index] = {"thought": answer["thought"], "helper": helper}
                lengths.append(len(answer["thought"]))
                if len(shown) < 5000:
                    shown.append((answer["kind"], answer["thought"], row["messages"][index]["content"],
                                  helper["arguments"] if helper else None, row["messages"][1]["content"][-300:]))
            new = inject(row, notes)
            stats["rows"] += 1
            stats["rows_with_thought"] += bool(notes)
            f.write(json.dumps(new, ensure_ascii=False) + "\n")
    if control:
        control.close()
    stats["with_thought"] = len(lengths)
    lines = ["# Thoughts written into the SFT mixture", "",
             "| rows | with a thought | decision steps | with a thought | teacher gave none | helpers proposed | "
             "helpers verified (kept) | wrong helper (step dropped) | dropped by the audit |",
             "|---|---|---|---|---|---|---|---|---|",
             f"| {stats['rows']} | {stats['rows_with_thought']} | {stats['steps']} | {stats['with_thought']} | "
             f"{stats['no_answer']} | {stats['helper_proposed']} | {stats['helper_verified']} | "
             f"{stats['helper_failed_dropped']} | {stats['dropped by the audit']} |", ""]
    if lengths:
        lines.append(f"thought length (characters): median {statistics.median(lengths):.0f}, "
                     f"p95 {sorted(lengths)[int(0.95 * len(lengths))]}, max {max(lengths)}")
    (d / "apply_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    random.Random(16).shuffle(shown)
    body = ["# Random decision steps with their thoughts", ""]
    for kind, thought, action, helper, request in shown[: args.samples]:
        body += [f"## {kind}", f"- request (end of the user message): {request}", f"- thought: {thought}",
                 f"- helper: {json.dumps(helper, ensure_ascii=False) if helper else '-'}", f"- action: {action}", ""]
    (d / "samples.md").write_text("\n".join(body), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
