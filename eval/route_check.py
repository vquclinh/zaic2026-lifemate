"""Would routing requests by kind to different finished runs beat the base system? (round 34)

Every run given here answered the same labelled real requests (dev + unseen, 374). A route sends the requests of one
kind (a value of one feature that is known at inference: the data batch, the length of the history, the length of the
heard request, the planner's mode, the number of apps it planned, the first app it planned) to another run. Routes are
chosen on one half of the requests (eval/splits/real_half_{a,b}.txt) and scored on the other, then the halves swap,
so every request is scored by routes that never saw it. Only one feature is routed at a time.

A route is taken only when the other run beats the base on that kind in the choosing half by `--margin` points over
at least `--min-n` requests. The report gives, per feature, the cross-checked gain over the base on all requests and
the routes that the whole set would choose. Aggregates only: no request text is written.

    python eval/route_check.py --data /content/data/train --base r33=/content/runs/round33/real_vote5 \
        --run it12=/content/runs/round28/base_real --run vote5_r30=/content/runs/round30/real_vote5 --out route.md
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.agent.rules30 import data_batch  # noqa: E402

SPLITS = Path(__file__).resolve().parent / "splits"
FEATURES = ("batch", "history", "words", "mode", "apps", "first_app")


def scores(run: Path) -> dict[str, float]:
    out = {}
    for line in (run / "scores.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = float(row["score"])
    return out


def _bucket(n: int, edges: tuple[int, ...], names: tuple[str, ...]) -> str:
    for edge, name in zip(edges, names):
        if n <= edge:
            return name
    return names[-1]


def features(sample: dict, log: dict) -> dict[str, str]:
    """What is known about a request before it is answered: from the sample and the base run's planner and transcript."""
    trace = log.get("trace") or {}
    plan = (trace.get("plan") or {}).get("plan") or {}
    planned = [str(c) for c in plan.get("calls") or []]
    apps = list(dict.fromkeys(c.split(".")[0] for c in planned))
    heard = ((log.get("transcripts") or {}).get("final_nbest") or [""])[0] or ""
    users = sum(1 for t in sample.get("history") or [] if t.get("role") == "user")
    return {"batch": data_batch(sample.get("context")) or "none",
            "history": _bucket(users, (0, 2), ("0", "1-2", "3+")),
            "words": _bucket(len(heard.split()), (12, 25), ("<=12", "13-25", "26+")),
            "mode": str(plan.get("mode") or "none"),
            "apps": _bucket(len(apps), (0, 1, 2), ("0", "1", "2", "3+")),
            "first_app": apps[0] if apps else "none"}


def choose(ids, feats, runs, base, feature, margin, min_n):
    """Per value of `feature`: the run to send it to (only values where another run is clearly better on `ids`)."""
    groups = defaultdict(list)
    for i in ids:
        groups[feats[i][feature]].append(i)
    routes = {}
    for value, members in groups.items():
        if len(members) < min_n:
            continue
        base_mean = statistics.fmean(runs[base][i] for i in members)
        best = max((name for name in runs if name != base),
                   key=lambda name: statistics.fmean(runs[name][i] for i in members), default=None)
        if best is not None and 100 * (statistics.fmean(runs[best][i] for i in members) - base_mean) >= margin:
            routes[value] = best
    return routes


def routed(ids, feats, runs, base, feature, routes) -> dict[str, float]:
    return {i: runs[routes.get(feats[i][feature], base)][i] for i in ids}


def cross_check(halves, feats, runs, base, feature, margin, min_n) -> dict:
    """Routes chosen on one half, scored on the other, both ways."""
    new, chosen, moved = {}, [], 0
    for pick, judge in ((halves[0], halves[1]), (halves[1], halves[0])):
        routes = choose(pick, feats, runs, base, feature, margin, min_n)
        chosen.append(routes)
        new.update(routed(judge, feats, runs, base, feature, routes))
        moved += sum(feats[i][feature] in routes for i in judge)
    ids = sorted(new)
    diff = [100 * (new[i] - runs[base][i]) for i in ids]
    half = 1.96 * statistics.stdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else 0.0
    return {"gain": statistics.fmean(diff), "half": half, "better": sum(d > 0 for d in diff),
            "worse": sum(d < 0 for d in diff), "routed": moved,
            "chosen": chosen}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="the train split folder (dev and unseen ids)")
    ap.add_argument("--base", required=True, help="name=run folder of the base system")
    ap.add_argument("--run", action="append", default=[], help="name=run folder of another finished run (repeat)")
    ap.add_argument("--margin", type=float, default=3.0, help="points a run must beat the base by on a kind")
    ap.add_argument("--min-n", type=int, default=15, help="fewest requests of a kind in the choosing half")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from lifemate.io.dataset import Split
    split = {s["id"]: s for s in Split.load(args.data).samples}
    base, base_dir = args.base.split("=", 1)
    dirs = {base: Path(base_dir), **{n: Path(d) for n, d in (r.split("=", 1) for r in args.run)}}
    halves = [SPLITS.joinpath(f"real_half_{h}.txt").read_text().split() for h in "ab"]
    ids = sorted(set(halves[0]) | set(halves[1]))
    runs, skipped = {}, []
    for name, d in dirs.items():
        sc = scores(d)
        if set(ids) <= set(sc):
            runs[name] = sc
        else:
            skipped.append(f"{name} ({len(set(ids) - set(sc))} requests missing)")
    assert base in runs, f"the base run {base} does not answer all {len(ids)} requests"
    feats = {}
    for i in ids:
        log_file = dirs[base] / "logs" / f"{i}.json"
        feats[i] = features(split[i], json.loads(log_file.read_text(encoding="utf-8")) if log_file.is_file() else {})

    lines = ["# Routing requests by kind to finished runs (cross-checked on the two halves)", "",
             f"base: {base} ({100 * statistics.fmean(runs[base][i] for i in ids):.2f} on {len(ids)} real requests); "
             f"margin {args.margin} points, at least {args.min_n} requests of a kind in the choosing half", ""]
    lines += ["| run | all |", "|---|---|"]
    lines += [f"| {n} | {100 * statistics.fmean(sc[i] for i in ids):.2f} |" for n, sc in runs.items()]
    if skipped:
        lines += ["", "left out (do not answer every request): " + ", ".join(skipped)]
    lines += ["", "| routed feature | gain over base (+-95%) | better / worse | requests routed | routes chosen on half a | on half b | on all |",
              "|---|---|---|---|---|---|---|"]
    for feature in FEATURES:
        r = cross_check(halves, feats, runs, base, feature, args.margin, args.min_n)
        full = choose(ids, feats, runs, base, feature, args.margin, 2 * args.min_n)
        fmt = lambda routes: ", ".join(f"{v}->{n}" for v, n in sorted(routes.items())) or "-"  # noqa: E731
        lines.append(f"| {feature} | {r['gain']:+.2f} +-{r['half']:.2f} | {r['better']} / {r['worse']} | {r['routed']} | "
                     f"{fmt(r['chosen'][0])} | {fmt(r['chosen'][1])} | {fmt(full)} |")
    lines += ["", "Kinds (all requests):", ""]
    for feature in FEATURES:
        counts = defaultdict(int)
        for i in ids:
            counts[feats[i][feature]] += 1
        lines.append(f"- {feature}: " + ", ".join(f"{v} {n}" for v, n in sorted(counts.items(), key=lambda x: -x[1])))
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
