"""Round 16, pilot check (CPU, seconds): what the teacher wrote for a random sample of jobs, to be read by hand before
the full teacher run (scripts/teacher_thoughts.py --sample N).

    python scripts/thought_pilot.py --dir runs/round16/thoughts --answers runs/round16/thoughts/teacher_pilot.jsonl \
        --out runs/round16/thoughts/pilot.md

The report holds the counts (unusable answers, helpers proposed and verified against the action, thought length,
words that give away that the action was shown) and N random steps plus the steps with a helper, each with the
request, the steps so far, the action, the thought and whether the helper is kept.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.actions import parse_action  # noqa: E402
from lifemate.training.thoughts import now_of, verify_helper  # noqa: E402

GIVEAWAY = re.compile(r"\b(correct|gold|expected|given action|provided action|the answer)\b", re.I)


def section(text: str, title: str, limit: int) -> str:
    m = re.search(rf"^# {re.escape(title)}[^\n]*\n(.*?)(?=^# |\Z)", text, re.S | re.M)
    body = m.group(1).strip() if m else ""
    return body if len(body) <= limit else body[:limit] + " …"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="the --out folder of scripts/thought_jobs.py")
    parser.add_argument("--answers", required=True)
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--helpers", type=int, default=10, help="extra steps shown among those with a helper")
    parser.add_argument("--compare", default=None, help="answers of another teacher run on the same jobs, shown "
                        "next to each thought (e.g. the run without thinking)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    d = Path(args.dir)
    answers = [json.loads(x) for x in Path(args.answers).read_text(encoding="utf-8").splitlines() if x.strip()]
    wanted = {a["key"] for a in answers}
    jobs, where = {}, {}
    for line in (d / "jobs.jsonl").read_text(encoding="utf-8").splitlines():
        job = json.loads(line)
        if job["key"] in wanted:
            jobs[job["key"]] = job
    for line in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for index, key in row["_steps"].items():
            if key in wanted and key not in where:
                where[key] = (row, int(index))

    stats, kinds, sources, lengths, checked = Counter(), Counter(), Counter(), [], {}
    for a in answers:
        stats["answers"] += 1
        kinds[a.get("kind")] += 1
        sources[str(jobs.get(a["key"], {}).get("source"))] += 1
        if not a.get("thought"):
            stats["unusable"] += 1
            continue
        lengths.append(len(a["thought"]))
        stats["giveaway"] += bool(GIVEAWAY.search(a["thought"]))
        if a.get("helper"):
            stats[f"helper {a['helper'].get('name')} proposed"] += 1
            row, index = where[a["key"]]
            ok = verify_helper(a["helper"], parse_action(row["messages"][index]["content"]).arguments, now_of(row))
            checked[a["key"]] = ok
            stats[f"helper {a['helper'].get('name')} verified"] += bool(ok)

    lines = ["# Teacher pilot", "", "| count | n |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(stats.items())]
    lines += ["", "by kind: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()),
              "by source: " + ", ".join(f"{k} {v}" for k, v in sources.most_common())]
    think = [a["thinking_chars"] for a in answers if "thinking_chars" in a]
    if any(think):
        lines.append(f"reasoning length (characters): median {statistics.median(think):.0f}, "
                     f"p95 {sorted(think)[int(0.95 * len(think))]}; answers with no final JSON "
                     f"(reasoning cut off): {sum(1 for a in answers if not a.get('raw'))}")
    if lengths:
        lines.append(f"thought length (characters): median {statistics.median(lengths):.0f}, "
                     f"p95 {sorted(lengths)[int(0.95 * len(lengths))]}, max {max(lengths)}")
    lines.append("")

    other = {}
    if args.compare:
        for x in Path(args.compare).read_text(encoding="utf-8").splitlines():
            if x.strip():
                o = json.loads(x)
                other[o["key"]] = o
    usable = [a for a in answers if a.get("thought")]
    rng = random.Random(16)
    shown = rng.sample(usable, min(args.n, len(usable)))
    keys = {a["key"] for a in shown}
    with_helper = [a for a in usable if a.get("helper") and a["key"] not in keys]
    shown += rng.sample(with_helper, min(args.helpers, len(with_helper)))
    for a in shown:
        text = jobs[a["key"]]["messages"][1]["content"]
        helper = a.get("helper")
        verdict = "-" if not helper else ("kept" if checked.get(a["key"]) else "dropped (does not give a value of the action)")
        lines += [f"## {a['kind']} · {jobs[a['key']].get('source')}", "```",
                  "history: " + section(text, "History", 600),
                  "request: " + section(text, "Final request", 600),
                  "clean request: " + section(text, "Clean request", 400),
                  "steps so far:\n" + section(text, "Steps so far", 1500),
                  "action: " + section(text, "Correct next action", 600), "```",
                  f"- thought: {a['thought']}",
                  f"- helper: {json.dumps(helper, ensure_ascii=False) if helper else '-'} ({verdict})"]
        if a["key"] in other:
            o = other[a["key"]]
            lines += [f"- other run: {o.get('thought')} | helper {json.dumps(o.get('helper'), ensure_ascii=False)}"]
        lines.append("")
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    head = next((i for i, x in enumerate(lines) if x.startswith("## ")), len(lines))
    print("\n".join(lines[:head]))


if __name__ == "__main__":
    main()
