"""Which adapters should vote together (round 29, CPU only, no model is run).

An ensemble gains only where its members disagree and the majority is right, and members much weaker than the best
one pull it down. So the members are chosen from measured runs, by a rule fixed before looking at any result:

1. Each candidate answered the same real requests alone (greedy, all rules). Candidates more than `--close` points
   below the base (the model that ships today) are left out: the members must have scores close to each other.
2. For every group of `--size` members that contains the base, the vote is simulated per request from the finished
   answers: two answers are the same when the final state is the same and every call matches the other's under the
   competition's own matching (free text by token-F1). The largest group of same answers wins; on a tie the base's
   answer stays. The simulated score counts the requests where the vote leaves the base's answer ("overrides") and
   how many of them it makes better or worse.
3. The group with the highest simulated score is kept (the first listed on a tie). `--budget` and `--params` leave
   out groups whose adapters do not fit the parameter limit.

The real ensemble votes at every step, not once per request, so the simulated score is a guide for the choice and
the GPU run of the chosen group is the measurement. The choice and the measurement use the same requests: with a
handful of groups to choose from the bias is small next to the interval of a 374-request run, and v4_gate and the
public test do not share it.

    python eval/ensemble_pick.py --data /content/data/train --base it12=runs/round28/base_real \
        --cand grpo24=runs/x/solo_grpo24 --cand a3=runs/x/solo_a+runs/x/solo_b --size 3 --out pick.json --report pick.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import real_gain  # noqa: E402  (same folder)

from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.scoring.matching import match_calls  # noqa: E402


def answers(runs: list[str]) -> dict[str, dict]:
    """id -> {"tool_calls", "state_hash"} of one model; several runs are pooled (their ids must not overlap)."""
    out: dict[str, dict] = {}
    for run in runs:
        for line in (Path(run) / "submission.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                assert row["id"] not in out, f"{run}: {row['id']} is in two runs"
                out[row["id"]] = row
    return out


def same_answer(a: dict, b: dict, fuzzy_of) -> bool:
    ca, cb = a.get("tool_calls") or [], b.get("tool_calls") or []
    if a.get("state_hash") != b.get("state_hash") or len(ca) != len(cb):
        return False
    return len(match_calls(ca, cb, fuzzy_of)) == len(ca) == len(match_calls(cb, ca, fuzzy_of))


def vote(rows: list[dict], fuzzy_of) -> int:
    """Index of the member whose answer the vote keeps: the earliest member of the largest group of same answers;
    member 0 (the base) when no group is larger than the base's."""
    groups: list[list[int]] = []
    for i, row in enumerate(rows):
        for g in groups:
            if same_answer(rows[g[0]], row, fuzzy_of):
                g.append(i)
                break
        else:
            groups.append([i])
    best = max(len(g) for g in groups)
    return min(g[0] for g in groups if len(g) == best)  # groups[0] holds the base, so a tie keeps it


def simulate(members: list[str], ans: dict[str, dict[str, dict]], score: dict[str, dict[str, float]], fuzzy_of) -> dict:
    ids = sorted(score[members[0]])
    base, voted, overrides, better, worse, oracle = 0.0, 0.0, 0, 0, 0, 0.0
    for i in ids:
        k = vote([ans[m][i] for m in members], fuzzy_of)
        s0, s = score[members[0]][i], score[members[k]][i]
        base, voted = base + s0, voted + s
        oracle += max(score[m][i] for m in members)
        if k != 0:
            overrides += 1
            better += s > s0 + 1e-9
            worse += s < s0 - 1e-9
    n = len(ids)
    return {"members": members, "n": n, "base": 100 * base / n, "voted": 100 * voted / n,
            "gain": 100 * (voted - base) / n, "overrides": overrides, "better": int(better), "worse": int(worse),
            "oracle": 100 * oracle / n}


def pick(base: str, cands: list[str], ans, score, fuzzy_of, size: int = 3, close: float = 1.5,
         params: dict[str, int] | None = None, budget: int | None = None) -> dict:
    solo = {}
    for c in cands:
        g = real_gain.gain(score[base], score[c])["all"]
        differ = sum(not same_answer(ans[base][i], ans[c][i], fuzzy_of) for i in score[base])
        solo[c] = {"score": g["new"], "gain": g["gain"], "half_ci": g["half_ci"], "better": g["better"],
                   "worse": g["worse"], "differ": differ, "close": g["gain"] >= -close}
    eligible = [c for c in cands if solo[c]["close"]]
    groups, skipped = [], []
    for combo in itertools.combinations(eligible, max(0, size - 1)):
        members = [base, *combo]
        if budget is not None and params is not None and sum(params.get(m, 0) for m in combo) > budget:
            skipped.append(members)
            continue
        groups.append(simulate(members, ans, score, fuzzy_of))
    kept = max(groups, key=lambda g: g["voted"]) if groups else None  # max keeps the first listed on a tie
    return {"base": base, "base_score": 100 * sum(score[base].values()) / len(score[base]), "solo": solo,
            "eligible": eligible, "groups": groups, "over_budget": skipped, "kept": kept["members"] if kept else None,
            "size": size, "close": close}


def report(res: dict) -> list[str]:
    lines = [f"## Members for the ensemble (base {res['base']}: {res['base_score']:.2f})", "",
             "| candidate alone | score | gain +-95% (better/worse) | answers that differ from the base | close enough |",
             "|---|---|---|---|---|"]
    for c, s in res["solo"].items():
        lines.append(f"| {c} | {s['score']:.2f} | {s['gain']:+.2f} +-{s['half_ci']:.2f} ({s['better']}/{s['worse']}) | "
                     f"{s['differ']} | {'yes' if s['close'] else 'no (more than ' + format(res['close'], '.1f') + ' below)'} |")
    lines += ["", f"Simulated vote per request, groups of {res['size']}:", "",
              "| members | simulated score (gain) | requests where the vote leaves the base (better/worse) | best member per request (ceiling) |",
              "|---|---|---|---|"]
    for g in sorted(res["groups"], key=lambda g: -g["voted"]):
        mark = " **kept**" if g["members"] == res["kept"] else ""
        lines.append(f"| {' + '.join(g['members'])}{mark} | {g['voted']:.2f} ({g['gain']:+.2f}) | "
                     f"{g['overrides']} ({g['better']}/{g['worse']}) | {g['oracle']:.2f} |")
    for members in res["over_budget"]:
        lines.append(f"| {' + '.join(members)} | over the parameter limit | | |")
    if not res["groups"]:
        lines.append("| (no group: fewer close candidates than the group needs) | | | |")
    return lines


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="split folder with <split>_tools_catalog.json")
    p.add_argument("--base", required=True, metavar="NAME=RUN")
    p.add_argument("--cand", action="append", default=[], metavar="NAME=RUN[+RUN]")
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--close", type=float, default=1.5)
    p.add_argument("--params", nargs="*", default=[], metavar="NAME=COUNT")
    p.add_argument("--budget", type=int, default=None, help="parameters left for the adapters next to the base")
    p.add_argument("--out", required=True)
    p.add_argument("--report", default=None)
    args = p.parse_args(argv)
    data = Path(args.data)
    found = sorted(p for p in data.glob("*_tools_catalog.json") if not p.name.startswith("._"))
    assert found, f"no <split>_tools_catalog.json in {data}"
    catalog = Catalog.load(found[0])
    fuzzy_of = lambda name: catalog.fuzzy_params(name) if name in catalog.tools else set()  # noqa: E731
    named = dict(x.split("=", 1) for x in [args.base, *args.cand])
    base = args.base.split("=", 1)[0]
    cands = [x.split("=", 1)[0] for x in args.cand]
    ans = {n: answers(runs.split("+")) for n, runs in named.items()}
    score = {n: real_gain.pooled(runs.split("+")) for n, runs in named.items()}
    for n in cands:
        assert set(score[n]) == set(score[base]), f"{n} answers other requests than {base}"
    params = {k: int(v) for k, v in (x.split("=", 1) for x in args.params)}
    res = pick(base, cands, ans, score, fuzzy_of, args.size, args.close, params or None, args.budget)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = report(res)
    if args.report:
        Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
