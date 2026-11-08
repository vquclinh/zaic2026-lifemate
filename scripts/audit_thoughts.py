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
<out>_drop.txt (key TAB flags of each flagged answer: scripts/apply_thoughts.py --drop gives those steps no thought,
except when every flag is about a number or a time and the helper of the answer is verified against the action).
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

NUMBER = re.compile(r"(?<![\w.])(\d[\d.,]*\d|\d)(?![\d])(?:\s*(k|K|M|tr|triệu|nghìn|ngàn|million|thousand)(?![A-Za-zÀ-ỹ]))?")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(T[\d:]+([+-]\d{2}:\d{2})?)?")
CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(AM|PM|am|pm|a\.m\.|p\.m\.)|(?:\b|(?<=\dT))(\d{1,2}):(\d{2})(?!\d)")
STOP_CUES = re.compile(r"\b(not|no|none|nothing|false|already|withdr\w*|cancel\w*|never mind|only|just|answered|"
                       r"handled|done|complete\w*|shown?|shows|showed|listed|found|result\w*|returned|reported|"
                       r"addressed|answer\w*|informational|info|check\w*|small talk|chat|greeting|thank\w*|"
                       r"missing|unavailable|isn't|is not|doesn't|does not|cannot|can't|without|neither|nor|"
                       r"above|below|under|over|less|more|higher|lower|exceeds?|insufficient|enough)\b", re.I)
ASK_CUES = re.compile(r"\b(missing|which|multiple|several|two|three|both|\d+ (\w+ )?(results|items|contacts|matches|"
                      r"entries|options|products|shows)|not (given|specified|stated|provided|mentioned|said|clear|"
                      r"known)|(didn't|did not|does not|doesn't) (specify|say|give|mention|state|tell)|unknown|"
                      r"unclear|ambiguous|unspecified|no (detail|info\w*|value)|cannot tell|ask|clarify)\b", re.I)
WRITE_BAD = re.compile(r"\b(need to ask|must ask|ask (the user|for)|is missing|are missing|missing required|"
                       r"cannot be (determined|inferred)|(didn't|did not) specify (the|a|which))\b", re.I)
STOP_BAD = re.compile(r"\b(\w+_id|required (parameter|value|field)s?|parameter '\w+')\b[^.]*\b(missing|not "
                      r"(given|specified|provided))|\bmissing\b[^.]*\b\w+_id\b", re.I)
SCALE = {"k": 1000, "K": 1000, "nghìn": 1000, "ngàn": 1000, "thousand": 1000, "M": 10 ** 6, "tr": 10 ** 6,
         "triệu": 10 ** 6, "million": 10 ** 6}


def _value(raw: str, scale: str | None) -> float | None:
    """A number written as 1,234,000 / 1.234.000 / 130.3M / 205k / 38.2."""
    if scale:
        try:
            return float(raw.replace(",", ".")) * SCALE[scale]
        except ValueError:
            return None
    groups = re.fullmatch(r"\d{1,3}([.,]\d{3})+", raw)
    if groups:
        return float(re.sub(r"[.,]", "", raw))
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return None


def numbers_of(text: str) -> set[float]:
    text = ISO_DATE.sub(" ", text)
    clocks = {m.span() for m in CLOCK.finditer(text)}
    out = set()
    for m in NUMBER.finditer(text):
        if any(a <= m.start() < b for a, b in clocks):
            continue
        v = _value(m.group(1), m.group(2))
        if v is not None:
            out.add(round(v, 2))
    return out


def clocks_of(text: str) -> set[int]:
    """Minutes after midnight of the clock times (HH:MM, 7 PM, 8:35 AM), ISO times included."""
    out = set()
    for m in CLOCK.finditer(text):
        if m.group(4):
            h, mi = int(m.group(4)), int(m.group(5))
        else:
            h, mi = int(m.group(1)), int(m.group(2) or 0)
            pm = m.group(3).lower().startswith("p")
            h = (h % 12) + (12 if pm else 0)
        if h < 24 and mi < 60:
            out.add(h * 60 + mi)
    return out


def closure(values: set[float], limit: int = 80) -> set[float]:
    """The values, their sums, differences and products two at a time (what a thought may compute)."""
    vals = sorted(values)[:limit]
    out = set(vals)
    for i, a in enumerate(vals):
        for b in vals[i:]:
            out |= {round(a + b, 2), round(abs(a - b), 2), round(a * b, 2)}
    return out


def flags_of(answer: dict, job: dict) -> list[str]:
    thought = drop_filler(answer.get("thought") or "")
    if not thought:
        return ["empty after filters"]
    out = []
    if not english_enough(thought):
        out.append("not English")
    prompt = job["messages"][1]["content"]
    known = closure(numbers_of(prompt))
    times = clocks_of(prompt)
    shifts = [int(b) for b in known if b == int(b) and b < 1440]
    minutes = (times | {(a - b) % 1440 for a in times for b in times}
               | {(a + b) % 1440 for a in times for b in shifts} | {(a - b) % 1440 for a in times for b in shifts})
    for v in numbers_of(thought):
        if v > 20 and v not in known and v not in minutes and not 1900 <= v <= 2100:
            out.append(f"number {v:g}")
    for t in clocks_of(thought):
        if t not in minutes and t not in times:
            out.append(f"time {t // 60:02d}:{t % 60:02d}")
    kind = answer.get("kind")
    if kind == "stop" and (not STOP_CUES.search(thought) or STOP_BAD.search(thought)):
        out.append("stop without a reason" if not STOP_CUES.search(thought) else "stop that says a value is missing")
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
            drop.append(a["key"] + "\t" + "; ".join(flags))
            for f in flags:
                by_flag[f.split(" ")[0] if f.startswith(("number", "time")) else f] += 1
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
