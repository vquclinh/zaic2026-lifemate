"""Round 16 (CPU, minutes): automatic checks of the teacher's thoughts before they are written into the mixture.

    python scripts/audit_thoughts.py --dir runs/round16/thoughts2 --out runs/round16/thoughts2/audit

Each answer of <dir>/teacher.jsonl is checked against its job (the teacher prompt, which holds the request, the
history, the results and the action):
- number: a number in the thought that is nowhere in the prompt (counts up to 20 are allowed: "2 contacts match");
- stop: a stop whose thought gives no reason not to act (no negation, no "already", "withdrew", "not installed", ...);
- ask: an ask whose thought names nothing missing or ambiguous;
- write: a write whose thought says something is missing or that it should ask;
- not English / filler: the filters of lifemate/training/thoughts.py (as scripts/apply_thoughts.py applies them).
Writes <out>.md (counts per kind and source, 40 flagged and 40 unflagged random answers with their job) and
<out>_drop.txt (the keys of the flagged answers: scripts/apply_thoughts.py --drop gives those steps no thought).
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

from lifemate.training.thoughts import drop_filler, english_enough  # noqa: E402

NUMBER = re.compile(r"\d[\d.,:]*\d|\d")
STOP_CUES = re.compile(r"\b(not|no|none|nothing|false|already|withdr\w*|cancel\w*|never mind|only|just|answered|"
                       r"handled|done|complete\w*|shown|read|returned|reported|small talk|chat|greeting|thank\w*|"
                       r"missing|unavailable|isn't|is not|doesn't|does not|cannot|can't|without|neither|nor|"
                       r"above|below|under|over|less|more|higher|lower|exceeds?)\b", re.I)
ASK_CUES = re.compile(r"\b(missing|which|multiple|several|two|three|\d+ (results|items|contacts|matches|entries)|"
                      r"not (given|specified|stated|provided|mentioned|said|clear|known)|unknown|unclear|"
                      r"ambiguous|unspecified|no (detail|info\w*|value)|does not say|doesn't say|cannot tell|ask)\b",
                      re.I)
WRITE_BAD = re.compile(r"\b(need to ask|must ask|ask (the user|for)|is missing|are missing|cannot be determined)\b",
                       re.I)


def numbers_of(text: str) -> set[str]:
    out = set()
    for raw in NUMBER.findall(text):
        if ":" in raw:
            out.add(raw if len(raw.split(":")[0]) == 2 else "0" + raw)
        else:
            out.add(re.sub(r"[.,]", "", raw).lstrip("0") or "0")
    return out


def flags_of(answer: dict, job: dict) -> list[str]:
    thought = drop_filler(answer.get("thought") or "")
    if not thought:
        return ["empty after filters"]
    out = []
    if not english_enough(thought):
        out.append("not English")
    context = numbers_of(job["messages"][1]["content"])
    for n in numbers_of(thought):
        if ":" in n:
            if n not in context and not any(x.startswith(n) for x in context):
                out.append(f"number {n}")
        elif n not in context and not (n.isdigit() and int(n) <= 20):
            out.append(f"number {n}")
    kind = answer.get("kind")
    if kind == "stop" and not STOP_CUES.search(thought):
        out.append("stop without a reason")
    if kind == "ask" and not ASK_CUES.search(thought):
        out.append("ask without a missing value")
    if kind == "write" and WRITE_BAD.search(thought):
        out.append("write that says ask")
    return out


def section(text: str, title: str, limit: int) -> str:
    m = re.search(rf"^# {re.escape(title)}[^\n]*\n(.*?)(?=^# |\Z)", text, re.S | re.M)
    body = m.group(1).strip() if m else ""
    return body if len(body) <= limit else body[:limit] + " …"


def show(answer: dict, job: dict, flags: list[str]) -> list[str]:
    text = job["messages"][1]["content"]
    return [f"## {answer.get('kind')} · {job.get('source')} · {', '.join(flags) or 'ok'}", "```",
            "request: " + section(text, "Clean request", 400),
            "steps so far:\n" + section(text, "Steps so far", 1200),
            "action: " + section(text, "Correct next action", 500), "```",
            f"- thought: {answer.get('thought')}",
            f"- helper: {json.dumps(answer.get('helper'), ensure_ascii=False)}", ""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="the --out folder of scripts/thought_jobs.py")
    parser.add_argument("--teacher", default=None, help="teacher answers (default <dir>/teacher.jsonl)")
    parser.add_argument("--out", required=True, help="prefix of <out>.md and <out>_drop.txt")
    parser.add_argument("--show", type=int, default=40)
    args = parser.parse_args()

    d = Path(args.dir)
    jobs = {}
    for line in (d / "jobs.jsonl").read_text(encoding="utf-8").splitlines():
        job = json.loads(line)
        jobs[job["key"]] = job
    answers = [json.loads(x) for x in Path(args.teacher or d / "teacher.jsonl").read_text(encoding="utf-8").splitlines()
               if x.strip()]
    total, flagged, by_flag = Counter(), Counter(), Counter()
    bad, good, drop = [], [], []
    for a in answers:
        job = jobs.get(a["key"])
        if job is None or not a.get("thought"):
            continue
        group = (a.get("kind"), job.get("source"))
        total[group] += 1
        flags = flags_of(a, job)
        if flags:
            flagged[group] += 1
            drop.append(a["key"])
            for f in flags:
                by_flag[f.split(" ")[0] if f.startswith("number") else f] += 1
            bad.append((a, job, flags))
        else:
            good.append((a, job, flags))
    lines = ["# Thought audit", "", f"{sum(total.values())} thoughts, {len(drop)} flagged", "",
             "| flag | n |", "|---|---|"] + [f"| {k} | {v} |" for k, v in by_flag.most_common()]
    kinds = sorted({k for k, _ in total})
    lines += ["", "| kind | thoughts | flagged | share |", "|---|---|---|---|"]
    for k in kinds:
        t = sum(v for (kk, _), v in total.items() if kk == k)
        f = sum(v for (kk, _), v in flagged.items() if kk == k)
        lines.append(f"| {k} | {t} | {f} | {f / max(t, 1):.1%} |")
    lines += ["", "| source | thoughts | flagged | share |", "|---|---|---|---|"]
    for s in sorted({s for _, s in total}):
        t = sum(v for (_, ss), v in total.items() if ss == s)
        f = sum(v for (_, ss), v in flagged.items() if ss == s)
        lines.append(f"| {s} | {t} | {f} | {f / max(t, 1):.1%} |")
    rng = random.Random(16)
    lines += ["", "# Flagged (random)", ""]
    for a, job, flags in rng.sample(bad, min(args.show, len(bad))):
        lines += show(a, job, flags)
    lines += ["# Not flagged (random)", ""]
    for a, job, flags in rng.sample(good, min(args.show, len(good))):
        lines += show(a, job, flags)
    Path(args.out + ".md").write_text("\n".join(lines), encoding="utf-8")
    Path(args.out + "_drop.txt").write_text("\n".join(drop) + "\n", encoding="utf-8")
    head = next((i for i, x in enumerate(lines) if x == "# Flagged (random)"), len(lines))
    print("\n".join(lines[:head]))


if __name__ == "__main__":
    main()
