"""How much choosing among several answers could gain (round 8: voting and a verifier on top of the chosen adapter).

Per set (dev, unseen), from three measurements of the same system:
- the base run (eval/run_eval.py, greedy decoding): its per-sample scores, error categories and submitted calls;
- k sampled rollouts per sample (scripts/rollouts.py --measure, the system's own sampling settings), each scored;
- optionally a run with step-level voting (agent.candidates / plan.candidates > 1), the deployable form of voting.

Reported:
- ceiling: per sample the best of the greedy answer and the k sampled ones. No selector can beat it, so it bounds a
  verifier (and voting) from above. "fixable" = greedy below its best: at least one sampled answer scored higher;
- where the right answer sits among the k + 1 answers: the most frequent one (voting over whole answers could find
  it) or a minority (only a verifier could). Whole-answer voting itself is not usable at inference (each answer
  needs its own ToolEnv session, and a sample gets exactly one), so it only tells which kind of selector fits;
- unanimous and wrong: all k + 1 answers agree and are wrong (no selector helps; the model needs to learn it);
- the step-level voting run against the base run, sample by sample (paired 95% bootstrap interval), with how often
  the candidates of a step disagreed and how often the vote overrode the greedy candidate, and its time per sample.

    python eval/ceiling.py --set dev runs/round7/dev_soup70 runs/round8/dev_vote5 runs/round8/dev_rollouts.jsonl \
        --set unseen ... --out runs/round8/ceiling
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.actions import canonical_call  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def answer_key(calls: list[dict]) -> str:
    return json.dumps([canonical_call(c) for c in calls or []], ensure_ascii=False)


def paired(base: dict[str, float], run: dict[str, float], n_boot: int = 10000, seed: int = 0) -> dict:
    ids = sorted(set(base) & set(run))
    diffs = [run[i] - base[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"delta": sum(diffs) / len(diffs), "low": means[int(0.025 * n_boot)], "high": means[int(0.975 * n_boot) - 1],
            "better": sum(d > 0 for d in diffs), "worse": sum(d < 0 for d in diffs), "n": len(ids)}


def vote_stats(run: Path) -> dict:
    steps = split = overridden = plans = plan_split = 0
    seconds = []
    for path in sorted((run / "logs").glob("*.json")):
        trace = json.loads(path.read_text(encoding="utf-8")).get("trace") or {}
        if "seconds" in trace:
            seconds.append(float(trace["seconds"]))
        vote = (trace.get("plan") or {}).get("vote")
        if vote:
            plans += 1
            plan_split += vote.get("distinct", 1) > 1
        for step in trace.get("steps") or []:
            vote = step.get("vote")
            if not vote:
                continue
            steps += 1
            split += vote.get("distinct", 1) > 1
            overridden += vote.get("chosen", 0) != 0
    seconds.sort()
    return {"steps": steps, "split_steps": split, "overridden": overridden, "plans": plans, "split_plans": plan_split,
            "seconds_mean": sum(seconds) / len(seconds) if seconds else float("nan"),
            "seconds_p95": seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))] if seconds else float("nan")}


def analyse(base_dir: Path, rollouts_path: Path, vote_dir: Path | None) -> dict:
    base = {r["id"]: r for r in read_jsonl(base_dir / "scores.jsonl")}
    calls = {r["id"]: r.get("tool_calls") or [] for r in read_jsonl(base_dir / "submission.jsonl")}
    rolls = defaultdict(list)
    for r in read_jsonl(rollouts_path):
        if not r.get("measure"):
            raise SystemExit(f"{rollouts_path}: not a measurement file (scripts/rollouts.py --measure)")
        rolls[r["id"]].append(r)
    missing = sorted(set(base) - set(rolls))
    k = Counter(len(v) for v in rolls.values()).most_common(1)[0][0] if rolls else 0
    rows, by_cat = [], defaultdict(lambda: Counter())
    for sid, b in base.items():
        greedy = float(b["score"])
        sampled = [float(r["score"]["score"]) for r in rolls.get(sid, [])]
        best = max([greedy] + sampled)
        keys = [answer_key(calls.get(sid))] + [answer_key(r["calls"]) for r in rolls.get(sid, [])]
        scores = [greedy] + sampled
        counts = Counter(keys)
        top = max(counts.values())
        majority = next(key for key in keys if counts[key] == top)  # ties go to the greedy answer (first)
        majority_score = scores[keys.index(majority)]
        fixable = best > greedy
        row = {"id": sid, "greedy": greedy, "mean_sampled": sum(sampled) / len(sampled) if sampled else greedy,
               "best": best, "fixable": fixable, "majority": majority_score, "distinct": len(counts),
               "unanimous_wrong": len(counts) == 1 and greedy < 1, "category": b.get("category")}
        rows.append(row)
        if greedy < 1:
            c = by_cat[b.get("category") or "?"]
            c["wrong"] += 1
            c["fixable"] += fixable
            c["by_majority"] += fixable and majority_score == best
            c["unanimous"] += row["unanimous_wrong"]
            c["lost"] += 1 - greedy
            c["recoverable"] += best - greedy
    out = {"rows": rows, "by_category": {k_: dict(v) for k_, v in by_cat.items()}, "k": k, "missing": missing}
    if vote_dir is not None and (vote_dir / "scores.jsonl").is_file():
        vote = {r["id"]: float(r["score"]) for r in read_jsonl(vote_dir / "scores.jsonl")}
        out["vote"] = {"mean": sum(vote.values()) / len(vote), **paired({i: float(b["score"]) for i, b in base.items()},
                                                                         vote), **vote_stats(vote_dir)}
        greedy_seconds = vote_stats(base_dir)
        out["vote"]["base_seconds_mean"] = greedy_seconds["seconds_mean"]
    return out


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", nargs=4, action="append", required=True,
                        metavar=("NAME", "BASE_RUN", "VOTE_RUN_OR_DASH", "ROLLOUTS"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines, summary = ["# Room for choosing among answers", ""], {}
    for name, base, vote, rollouts in args.set:
        r = analyse(Path(base), Path(rollouts), None if vote == "-" else Path(vote))
        rows = r["rows"]
        n = len(rows)
        greedy, best = mean(x["greedy"] for x in rows), mean(x["best"] for x in rows)
        wrong = [x for x in rows if x["greedy"] < 1]
        fixable = [x for x in rows if x["fixable"]]
        by_majority = [x for x in fixable if x["majority"] == x["best"]]
        unanimous = [x for x in rows if x["unanimous_wrong"]]
        summary[name] = {"n": n, "k": r["k"], "greedy": greedy, "mean_sampled": mean(x["mean_sampled"] for x in rows),
                         "ceiling": best, "fixable": len(fixable), "fixable_by_majority": len(by_majority),
                         "wrong": len(wrong), "unanimous_wrong": len(unanimous),
                         "gain_if_majority_fixed": sum(x["best"] - x["greedy"] for x in by_majority) / n,
                         "vote": r.get("vote")}
        lines += [f"## {name}", "",
                  f"- samples {n}, {r['k']} sampled answers each" + (f" (missing for {len(r['missing'])})"
                                                                       if r["missing"] else ""),
                  f"- greedy {greedy:.4f}; one sampled answer on average {summary[name]['mean_sampled']:.4f}; "
                  f"**ceiling (best of greedy + {r['k']} sampled) {best:.4f} (+{best - greedy:.4f})**",
                  f"- wrong under greedy: {len(wrong)}; a sampled answer did better on {len(fixable)}; the best answer "
                  f"was the most frequent one on {len(by_majority)} of them "
                  f"(+{summary[name]['gain_if_majority_fixed']:.4f} if all of those were fixed), a minority answer on "
                  f"{len(fixable) - len(by_majority)}; all {r['k'] + 1} answers the same and wrong on {len(unanimous)}",
                  "", "| greedy error category | wrong | lost | a sampled answer did better | best was the majority | "
                  "recoverable | all answers the same |", "|---|---|---|---|---|---|---|"]
        for cat, c in sorted(r["by_category"].items(), key=lambda kv: -kv[1]["lost"]):
            lines.append(f"| {cat} | {c['wrong']} | {c['lost'] / n:.4f} | {c['fixable']} | {c['by_majority']} | "
                         f"{c['recoverable'] / n:.4f} | {c['unanimous']} |")
        v = r.get("vote")
        if v:
            lines += ["", f"**Step-level voting run: {v['mean']:.4f}, {v['delta']:+.4f} [{v['low']:+.3f}, "
                          f"{v['high']:+.3f}] against greedy ({v['better']} better / {v['worse']} worse)**",
                      f"- steps with a vote {v['steps']}: candidates disagreed on {v['split_steps']}, the vote overrode "
                      f"the greedy candidate on {v['overridden']}; plans with a vote {v['plans']}, split "
                      f"{v['split_plans']}",
                      f"- agent seconds per sample: {v['seconds_mean']:.2f} (p95 {v['seconds_p95']:.2f}) against "
                      f"{v['base_seconds_mean']:.2f} greedy"]
        lines.append("")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
