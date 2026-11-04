"""Round 5: the DPO training file from the pairs of several rollout sets (scripts/build_preferences.py outputs), with
the cheap gate of notebook 07 (G1) and a report of which errors the pairs correct.

    python scripts/dpo_pairs.py --pref runs/round5/pref/dpo_hard runs/round5/pref/dpohw_w61 \
        runs/round5/pref/dpo_invented --data /content/synth/dpo_hard /content/synth/dpo_hard2 \
        /content/synth/dpohw_w61 /content/synth/dpo_invented --out runs/round5/pairs

Each pair gets its kind (training/preferences.py, pair_kind: the decisions ask or act, go on or stop, the plan's
mode; or another tool, other arguments, unparsable output); plan pairs share the chosen request on both sides
(align_plan_request); a sample keeps at most --max-per-sample pairs, decisions first. --data gives each sample's
template (a renamed-world sample takes its source sample's, so pass the source split as well).

writes <out>/pairs.jsonl (rows for scripts/train_lora.py --objective dpo), <out>/stats.json and <out>/report.md. The
gate passes with at least --min-pairs pairs, --min-decision of them decisions.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.dataset import Split, read_jsonl, write_jsonl  # noqa: E402
from lifemate.training.preferences import DECISION_KINDS, PAIR_KINDS, select_pairs  # noqa: E402


def templates_of(folders: list[str]) -> dict[str, str]:
    """sample id -> template name, through source_id for renamed-world samples."""
    samples = {s["id"]: s for folder in folders for s in Split.load(folder).samples}

    def template(s, depth=0):
        name = (s.get("synth") or {}).get("template")
        if name or depth > 3:
            return name or "?"
        source = samples.get(s.get("source_id"))
        return template(source, depth + 1) if source is not None and source is not s else "?"
    return {sid: template(s) for sid, s in samples.items()}


def table(counter: Counter, head: str, total: int) -> list[str]:
    lines = [f"| {head} | pairs | share |", "|---|---|---|"]
    lines += [f"| {k} | {v} | {v / max(1, total):.0%} |" for k, v in counter.most_common()]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pref", nargs="+", required=True, help="build_preferences.py output folders, one per set")
    parser.add_argument("--data", nargs="*", default=[], help="split folders, for the template of each sample")
    parser.add_argument("--max-per-sample", type=int, default=2)
    parser.add_argument("--min-pairs", type=int, default=500)
    parser.add_argument("--min-decision", type=int, default=150)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    templates = templates_of(args.data) if args.data else {}
    rows, rollouts = [], {}
    for folder in args.pref:
        name = Path(folder).name
        for row in read_jsonl(Path(folder) / "dpo.jsonl"):
            rows.append(dict(row, set=name, template=templates.get(row["id"], "?")))
        stats_path = Path(folder) / "stats.json"
        rollouts[name] = json.loads(stats_path.read_text()) if stats_path.is_file() else {}
    kept, dropped = select_pairs(rows, args.max_per_sample)
    kinds = Counter(r["kind"] for r in kept)
    decision = sum(kinds[k] for k in DECISION_KINDS)
    passed = len(kept) >= args.min_pairs and decision >= args.min_decision

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pairs.jsonl", kept)
    stats = {"pairs_found": len(rows), "pairs": len(kept), "decision_pairs": decision, "dropped": dropped,
             "samples_with_pairs": len({(r["id"], r.get("transcripts")) for r in kept}),
             "kinds": {k: kinds[k] for k in PAIR_KINDS if kinds[k]},
             "sets": dict(Counter(r["set"] for r in kept)),
             "templates": dict(Counter(r["template"] for r in kept).most_common()),
             "rollouts": rollouts, "max_per_sample": args.max_per_sample,
             "thresholds": {"pairs": args.min_pairs, "decision_pairs": args.min_decision}, "passed": passed}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))

    lines = [f"# DPO pairs: {len(kept)} kept ({decision} decisions) of {len(rows)} found",
             "", f"Gate G1: at least {args.min_pairs} pairs and {args.min_decision} decision pairs: "
             + ("PASSED" if passed else "NOT PASSED"), "",
             f"Left out: {dropped['over_cap']} over the cap of {args.max_per_sample} per sample, "
             f"{dropped['duplicate']} duplicates, {dropped['same_after_alignment']} equal after the plan alignment.",
             "", "## Rollouts per set", "", "| set | samples | perfect rollouts | imperfect | left good contexts | pairs found | pairs kept |",
             "|---|---|---|---|---|---|---|"]
    for name, st in rollouts.items():
        lines.append(f"| {name} | {st.get('groups', '?')} | {st.get('perfect', '?')} | {st.get('imperfect', '?')} | "
                     f"{st.get('left_good_contexts', '?')} | {st.get('pairs', '?')} | {stats['sets'].get(name, 0)} |")
    lines += ["", "## Kinds (decisions first)", ""]
    lines += ["| kind | pairs | share |", "|---|---|---|"]
    lines += [f"| {k}{' (decision)' if k in DECISION_KINDS else ''} | {kinds[k]} | {kinds[k] / max(1, len(kept)):.0%} |"
              for k in PAIR_KINDS if kinds[k]]
    by_set_kind = Counter((r["set"], r["kind"]) for r in kept)
    lines += ["", "## Kinds per set", "", "| set | " + " | ".join(k for k in PAIR_KINDS if kinds[k]) + " |",
              "|---|" + "---|" * sum(1 for k in PAIR_KINDS if kinds[k])]
    for name in rollouts:
        lines.append(f"| {name} | " + " | ".join(str(by_set_kind[(name, k)]) for k in PAIR_KINDS if kinds[k]) + " |")
    lines += ["", "## Templates (top 30)", ""] + table(Counter(r["template"] for r in kept), "template", len(kept))[:32]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / 'pairs.jsonl'}")


if __name__ == "__main__":
    main()
