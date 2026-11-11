"""CPU gate for the round-12 rule families (lifemate/agent/rules.py): finished runs WITHOUT rules are replayed
through the same `Rules` object the agent uses, and every changed answer is re-scored by replaying its calls in a
fresh ToolEnv (hash and F1 exact). No model is run.

Replay of one answer: its executed calls are offered to the rules one by one, in order, with the real results of a
fresh ToolEnv of the sample (an inserted read gets its real result too):
    run      the call is kept with the corrected arguments
    insert   the read is added first, then the same call is offered again
    after    a read that empty_relax adds right after an executed read
    replace  the new call is kept instead; after an ask the answer ends
    block    the call is dropped (the model is assumed to go on with its next call)
The model would decide again after an insert, a replace or a block, so this is an estimate; the GPU run is the
measure.

    python scripts/rule_gates.py --data /content/data/train \
        --run soup70 dev runs/round7/dev_soup70 --run soup70 unseen runs/round7/unseen_soup70 \
        --run it12 dev runs/round10/dev_it12 --run it12 unseen runs/round10/unseen_it12 --out runs/round12/gates

Writes <out>/report.md (one row per rule and one for all of them, per run and set) and <out>/fired.jsonl (every
changed answer with its calls before and after).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.rules import RULE_NAMES, Rules  # noqa: E402
from lifemate.io.catalog import ASK_TOOL, Catalog  # noqa: E402
from lifemate.io.dataset import Split  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402
from lifemate.scoring.scorer import Scorer  # noqa: E402

from layer_gates import Run, canon, paired  # noqa: E402  (same folder)


def executed(log: dict) -> list[dict]:
    steps = (log.get("trace") or {}).get("steps") or []
    return [{"name": s["name"], "arguments": s.get("arguments") or {}} for s in steps
            if s.get("kind") == "call" and "result" in s]


def replay(sample: dict, log: dict, catalog: Catalog, zaic, enabled) -> tuple[list[dict], list[str]]:
    """The answer the rules would have produced from the logged calls, and the rules that changed something."""
    nbest = (log.get("transcripts") or {}).get("final_nbest") or [""]
    rules = Rules(catalog, sample, nbest[0], enabled)
    env = zaic.tool_env(sample["id"])
    out: list[dict] = []

    def do(call):
        out.append(call)
        result = env.call(call["name"], call["arguments"])
        rules.record(call, result)
        follow = rules.after(call, result)  # empty_relax: the read runs right away
        if follow is not None:
            out.append(follow.call)
            rules.record(follow.call, env.call(follow.call["name"], follow.call["arguments"]))

    for call in executed(log):
        for _ in range(4):  # at most a few inserted reads before one call
            act = rules.before(call)
            if act is None or act.kind != "insert":
                break
            do(act.call)
        if act is None:
            do(call)
        elif act.kind in ("run", "insert"):
            do(act.call if act.kind == "run" else call)
        elif act.kind == "replace":
            do(act.call)
            if act.call["name"] == ASK_TOOL:
                break
        # block: dropped
        if out and out[-1]["name"] == ASK_TOOL:
            break
    else:  # the model stopped: an ask a rule left pending is added (ask_later); other stop rules are not replayed
        act = rules._ask_pending()
        if act is not None:
            rules.fired.append(act.rule)
            out.append(act.call)
    return out, rules.fired


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "SET", "DIR"))
    ap.add_argument("--rules", nargs="+", default=list(RULE_NAMES))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    split = Split.load(args.data)
    catalog = Catalog.load(split.catalog_path)
    zaic = load_zaic_tools(split.split_dir, split.name)
    scorer = Scorer(zaic, catalog)
    samples = split.by_id()
    cache: dict[tuple[str, str], float] = {}

    def rescore(sid, calls):
        key = (sid, canon(calls))
        if key not in cache:
            cache[key] = scorer.score(samples[sid], calls).score
        return cache[key]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table: dict[str, dict[str, str]] = defaultdict(dict)
    fired_rows = []
    variants = [(r, [r]) for r in args.rules] + [("all " + "+".join(args.rules), args.rules)]
    columns = []
    for name, set_name, d in args.run:
        run = Run(name, set_name, Path(d))
        ids = [i for i in run.score if i in run.calls and i in samples]
        col = f"{set_name} {name}"
        columns.append(col)
        base = sum(run.score[i]["score"] for i in ids) / len(ids)
        print(f"[{col}] {len(ids)} requests, score {base:.4f}", flush=True)
        for label, enabled in variants:
            diffs, n_fired = [], 0
            for sid in ids:
                log = run.log(sid)
                old = run.score[sid]["score"]
                if not log:
                    diffs.append(0.0)
                    continue
                calls, fired = replay(samples[sid], log, catalog, zaic, enabled)
                if not fired or canon(calls) == canon(run.calls[sid]):
                    diffs.append(0.0)
                    continue
                n_fired += 1
                new = rescore(sid, calls)
                diffs.append(new - old)
                if label.startswith("all"):
                    fired_rows.append({"run": name, "set": set_name, "id": sid, "rules": fired, "old": old,
                                       "new": new, "before": run.calls[sid], "after": calls})
            table[label][col] = f"{paired(diffs)}, changes {n_fired}"
            print(f"  {label:40s} {table[label][col]}", flush=True)

    lines = ["# Rule gates (CPU replay through lifemate/agent/rules.py, re-scored)", "",
             "Points x100 per set, paired 95% interval, requests better / worse, and how many answers change.", ""]
    for col in columns:
        lines += [f"## {col}", ""] + [f"- {label}: {table[label].get(col, '')}" for label, _ in variants] + [""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    with (out_dir / "fired.jsonl").open("w", encoding="utf-8") as f:
        for r in fired_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out_dir}/report.md and fired.jsonl ({len(fired_rows)} changed answers with all rules)")


if __name__ == "__main__":
    main()
