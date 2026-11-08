"""Why a run gets the round-4 held-out set wrong (notebook 06, gate): each wrong sample (score < 1) is put in one of the
four habits round 4 teaches, or in "other".

    python eval/habits.py --run runs/round4/v4_gate_sft2 --data /content/synth/v4_gate --out runs/round4/v4_gate_habits

A wrong sample is, in this order:
  ask         the gold asks and the prediction does not end with that ask, or the gold acts and the prediction asks;
  source      a source template (profile, history or message gives the search value) whose key calls are not all in the
              prediction (a guessed search value, or the message not read);
  reuse       a reuse template whose write is not in the prediction, or with reads of the app the gold does not make;
  read_first  a read_first template's write differs from the gold one, or (any template) the prediction writes with an
              ID that no earlier result of its own and no history turn shows (a guessed ID);
  other       anything else (wrong values, a condition, spoken noise, a missing action).
The habit of a template is lifemate/synth/scenarios/v4_heldout.HABITS; samples of other templates can only be ask,
read_first or other.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402
from lifemate.scoring.matching import calls_match  # noqa: E402
from lifemate.synth.scenarios.v4_heldout import HABITS  # noqa: E402

ASK = "sys.ask_missing_info"
FOUR = ("ask", "read_first", "source", "reuse")


def _leaves(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            _leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _leaves(v, out)
    elif obj is not None:
        out.add(str(obj))
    return out


def _has(calls, call, catalog) -> bool:
    return any(calls_match(p, call, catalog.fuzzy_params(call["name"])) for p in calls)


def classify(sample: dict, pred: list[dict], pred_results: list[dict], catalog: Catalog) -> str:
    gold = sample["label"]["tool_calls"]
    g_ask = bool(gold) and gold[-1]["name"] == ASK
    p_ask = bool(pred) and pred[-1].get("name") == ASK
    if g_ask and not (p_ask and calls_match(pred[-1], gold[-1], set())):
        return "ask"
    if p_ask and not g_ask:
        return "ask"
    habit, tools = HABITS.get((sample.get("synth") or {}).get("template"), ("plain", []))
    key_calls = [g for g in gold if g["name"] in tools]
    if habit in ("read_first", "source") and not all(_has(pred, g, catalog) for g in key_calls):
        return habit
    if habit == "reuse":
        apps = {t.split(".")[0] for t in tools}
        extra_reads = [p for p in pred if p.get("name", "").split(".")[0] in apps and catalog.kind(p.get("name", "")) == "read"
                       and not _has(gold, p, catalog)]
        if extra_reads or not all(_has(pred, g, catalog) for g in key_calls):
            return "reuse"
    shown = set()
    for turn in sample.get("history") or []:
        if turn.get("role") == "assistant":
            _leaves(turn.get("text"), shown)
            _leaves(turn.get("tool_results"), shown)
    for c, r in zip(pred, pred_results):
        name = c.get("name", "")
        if catalog.kind(name) == "write":
            for key in catalog.ref_params(name):
                v = (c.get("arguments") or {}).get(key)
                if v not in (None, "", []) and any(str(x) not in shown for x in (v if isinstance(v, list) else [v])):
                    return "read_first"
        _leaves(r, shown)
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="eval/run_eval.py output folder (scores.jsonl, submission.jsonl)")
    parser.add_argument("--data", required=True, help="the labelled split the run was made on")
    parser.add_argument("--out", required=True, help="writes <out>.json and <out>.md")
    args = parser.parse_args()
    split = Split.load(args.data)
    catalog = Catalog.load(split.catalog_path)
    zaic = load_zaic_tools(split.split_dir, split.name)
    samples = split.by_id()
    subs = {r["id"]: r for r in read_jsonl(Path(args.run) / "submission.jsonl")}
    rows = read_jsonl(Path(args.run) / "scores.jsonl")
    per, per_t, examples = Counter(), defaultdict(Counter), defaultdict(list)
    for r in rows:
        s = samples[r["id"]]
        t = (s.get("synth") or {}).get("template", "?")
        per_t[t]["n"] += 1
        if r["score"] >= 1:
            continue
        pred = subs.get(r["id"], {}).get("tool_calls") or []
        env = zaic.tool_env(r["id"])
        results = [env.call(c.get("name", ""), c.get("arguments") or {}) for c in pred]
        h = classify(s, pred, results, catalog)
        per[h] += 1
        per_t[t][h] += 1
        per_t[t]["wrong"] += 1
        if len(examples[h]) < 6:
            examples[h].append({"id": r["id"], "template": t, "text": s.get("audio_text"),
                                "gold": [[c["name"], c.get("arguments")] for c in s["label"]["tool_calls"]],
                                "pred": [[c.get("name"), c.get("arguments")] for c in pred]})
    wrong = sum(per.values())
    share = sum(per[h] for h in FOUR) / wrong if wrong else 0.0
    report = {"samples": len(rows), "wrong": wrong, "habits": dict(per), "share_in_four": round(share, 4),
              "templates": {t: dict(c) for t, c in per_t.items()}, "examples": dict(examples)}
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Habits: {wrong} wrong of {len(rows)}, {share:.0%} in the four habits", "",
             "| habit | wrong samples | share |", "|---|---|---|"]
    lines += [f"| {h} | {per[h]} | {per[h] / wrong:.0%} |" for h in FOUR + ("other",) if wrong]
    lines += ["", "| template | habit | n | wrong | " + " | ".join(FOUR + ("other",)) + " |", "|---" * 9 + "|"]
    for t, c in sorted(per_t.items(), key=lambda kv: -kv[1]["wrong"]):
        lines.append(f"| {t} | {HABITS.get(t, ('?',))[0]} | {c['n']} | {c['wrong']} | " + " | ".join(str(c[h]) for h in FOUR + ("other",)) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
