"""Round 17 (CPU, seconds): argument rules applied to a FINISHED submission, without the LLM.

    python scripts/patch_submission.py --data /content/data/public_test --submission runs/submission/public_x.jsonl \
        --cache runs/submission/public_asr_cache.jsonl --rules days_hours --out runs/submission/public_x_days.jsonl

Each sample's calls are replayed in its own ToolEnv in order; before each call the enabled rules of
lifemate/agent/rules.py are asked, and only their "run" actions (the same call with corrected arguments) are applied.
Rules that would make the model decide again (insert / replace / block) are not used: there is no model here. The
state hash is the one of the replayed calls. The rule sees what the runtime sees: the 1-best of the final request
(--cache) and the sample's history. Writes the patched submission and <out>.md (every changed call).

This is the same correction the agent loop makes at inference time with agent.rules (a rule that runs before the
call is executed), so the patched file is what a fresh run would give whenever the model's later steps do not depend
on the corrected argument.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.rules import Rules  # noqa: E402
from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl, write_jsonl  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--cache", required=True, help="transcript cache: the 1-best the rules read")
    parser.add_argument("--rules", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    split = Split.load(args.data)
    catalog = Catalog.load(split.catalog_path)
    zaic = load_zaic_tools(split.split_dir, split.name)
    samples = {s["id"]: s for s in split.samples}
    cache = {r["id"]: r for r in read_jsonl(args.cache)}
    lines, report = [], []
    for row in read_jsonl(args.submission):
        sample = samples[row["id"]]
        heard = ((cache.get(row["id"]) or {}).get("final_nbest") or [""])[0]
        rules = Rules(catalog, sample, heard, args.rules)
        env = zaic.tool_env(row["id"])
        for call in row["tool_calls"]:
            act = rules.before(call)
            if act is not None and act.kind == "run" and act.call is not None:
                report.append(f"- {row['id']} [{act.rule}] {call['name']} {json.dumps(call.get('arguments'), ensure_ascii=False)}"
                              f" -> {json.dumps(act.call.get('arguments'), ensure_ascii=False)}\n  - heard: {heard}")
                call = act.call
            result = env.call(call["name"], call.get("arguments") or {})
            rules.record(call, result)
        lines.append({"id": row["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()})
    write_jsonl(args.out, lines)
    changed = len({r.split()[1] for r in report})
    Path(args.out + ".md").write_text(f"# {changed} samples changed by {', '.join(args.rules)}\n\n" + "\n".join(report)
                                      + "\n", encoding="utf-8")
    print(f"{len(lines)} lines -> {args.out}; {changed} samples changed")
    print("\n".join(report))


if __name__ == "__main__":
    main()
