"""Round 16, step 2c (CPU, minutes): counterfactual ask twins of an SFT file (lifemate/training/ask_pairs.py).

    python scripts/make_ask_pairs.py --data runs/round16/sft_thought.jsonl --n 1500 --out runs/round16/ask_twins.jsonl

The twins get a thought (and the system message the thought rules) when the SFT file has thoughts (THOUGHT_RULES in
its system messages), so they can be appended to it as they are; they never change the source file. Writes the
twins, <out>.report.md (twin points per write tool and ID parameter, how many matches) and <out>.samples.md (30
random twins: the request, the list with the twin, the ask).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.actions import parse_action  # noqa: E402
from lifemate.prompt.builder import THOUGHT_RULES  # noqa: E402
from lifemate.training.ask_pairs import candidates, make_twin, request_text  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="an SFT file (rows with messages and targets)")
    parser.add_argument("--n", type=int, default=1500, help="at most this many twins (a random subset)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines() if x.strip()]
    thought = bool(rows) and THOUGHT_RULES in (rows[0]["messages"][0].get("content") or "")
    twins, seen, stats, tools = [], set(), Counter(), Counter()
    for row in rows:
        points = candidates(row)
        stats["rows"] += 1
        if not points:
            continue
        stats["rows with a twin point"] += 1
        twin = make_twin(row, rng.choice(points), rng, thought)
        if twin is None:
            stats["no free ID"] += 1
            continue
        key = json.dumps(twin["messages"], ensure_ascii=False)
        if key in seen:
            stats["duplicate (same trajectory twice in the mixture)"] += 1
            continue
        seen.add(key)
        twins.append(twin)
    rng.shuffle(twins)
    twins = twins[: args.n]
    for t in twins:
        tools[(parse_action(t["messages"][-1]["content"]).arguments["tool_name"], t["twin"]["param"])] += 1
        stats[f"matches after the twin: {t['twin']['matches']}"] += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for t in twins:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    lines = ["# Ask twins", "", f"source {args.data}; thoughts {'on' if thought else 'off'}; kept {len(twins)}", "",
             "| count | n |", "|---|---|"] + [f"| {k} | {v} |" for k, v in stats.items()]
    lines += ["", "| write tool | ID parameter | twins |", "|---|---|---|"]
    lines += [f"| {k[0]} | {k[1]} | {v} |" for k, v in tools.most_common()]
    Path(str(out) + ".report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    body = ["# Random ask twins", ""]
    for t in twins[:30]:
        read = next(m["content"] for m in reversed(t["messages"][:-1]) if m.get("role") != "assistant"
                    and t["twin"]["new_id"] in (m.get("content") or ""))
        body += [f"## {t['twin_of']}", f"- request: {request_text(t)}", f"- list: {read[:900]}",
                 f"- ask: {t['messages'][-1]['content']}", f"- the original wrote with {t['twin']['id']}", ""]
    Path(str(out) + ".samples.md").write_text("\n".join(body), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
