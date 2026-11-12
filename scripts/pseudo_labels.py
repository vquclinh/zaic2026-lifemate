"""Round 25, proposal A2: pseudo labels on the public test from the agreement of the system's own answers.

For every request the system answers greedily (the submission) and k more times with sampling (scripts/rollouts.py,
same model, rules and transcripts). Two answers *agree* when one scores 1 against the other with the competition
metric (scoring/scorer.py: same calls with exact arguments equal, free-text arguments at token F1 > 0.6, same state
hash). The chosen answer of a request is the sampled answer most others agree with; its *votes* are the sampled answers
that agree with it (itself included). A request becomes a pseudo label only when the greedy answer agrees with the
chosen one and the votes reach a threshold.

The threshold is set on labelled sets first (`gate`): dev and unseen (real speech, the train apps) and the measuring
set of round 25 (meas_real25: the 11 public-only apps, synthetic N-best). Agreement is not correctness (round 8:
soup70's unanimous answers on dev were right about 81% of the time), so the gate reports, for each threshold, how many
requests pass and how many of those the chosen answer gets fully right (score 1), separately for requests on a
public-only app and the others. A group's threshold is the loosest one whose precision reaches --precision on every
labelled set of that group with at least --min-kept requests kept; a group with none gets no pseudo label.

`select` then applies the thresholds to the public rollouts (rows with the conversation, scripts/rollouts.py
--unlabelled) and writes, for each request kept, one trajectory of the chosen answer: SFT rows in the format of
scripts/build_sft.py, which scripts/train_lora.py reads. dev and unseen rows are measurement rows (rollouts.py
--measure: no conversation) and can never become training data.

    python scripts/pseudo_labels.py gate --set dev=<data>:<measure rollouts>:<greedy run> ... --out gate.md --choice choice.json
    python scripts/pseudo_labels.py select --data <public split> --rollouts <public rollouts> --greedy <submission jsonl> \
        --choice choice.json --out pseudo.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.catalog import ASK_TOOL, Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.scoring.scorer import score_calls  # noqa: E402

PUBLIC_ONLY = frozenset({"stocks", "translator", "grocery", "recipes", "public_transit", "parking", "train_bus_tickets",
                         "ecommerce", "event_tickets", "habit_tracker", "pantry"})
GROUPS = ("public_apps", "train_apps")


def agree(a: dict, b: dict, fuzzy_of) -> bool:
    """Whether answer `a` scores 1 when `b` is taken as the gold ({"calls", "state_hash"} each)."""
    return score_calls("", a["calls"], a.get("state_hash"), b["calls"], b.get("state_hash"), fuzzy_of).score == 1.0


def choose(answers: list[dict], fuzzy_of) -> tuple[int, int]:
    """(index of the answer most others agree with, its votes, itself included); ties go to the earlier answer."""
    best, votes = 0, -1
    for i, a in enumerate(answers):
        v = sum(agree(b, a, fuzzy_of) for b in answers)
        if v > votes:
            best, votes = i, v
    return best, votes


def group_of(calls: list[dict]) -> str:
    return "public_apps" if any(c["name"].split(".")[0] in PUBLIC_ONLY for c in calls) else "train_apps"


def is_ask(calls: list[dict]) -> bool:
    return bool(calls) and calls[-1]["name"] == ASK_TOOL


def requests(rollouts: list[dict], greedy: dict[str, dict], fuzzy_of, k: int | None = None) -> list[dict]:
    """One row per request: the chosen sampled answer, its votes out of k, whether the greedy answer agrees, its group,
    and (on labelled sets) the chosen answer's score."""
    by_id = defaultdict(list)
    for r in rollouts:
        if not r.get("error"):
            by_id[r["id"]].append(r)
    out = []
    for sid, rows in sorted(by_id.items()):
        rows.sort(key=lambda r: r["rollout"])
        if k is not None:
            rows = rows[:k]
        answers = [{"calls": r["calls"], "state_hash": r.get("state_hash")} for r in rows]
        i, votes = choose(answers, fuzzy_of)
        g = greedy.get(sid)
        score = rows[i].get("score")
        out.append({"id": sid, "rollout": rows[i]["rollout"], "votes": votes, "k": len(rows), "calls": answers[i]["calls"],
                    "greedy_agrees": g is not None and agree(g, answers[i], fuzzy_of),
                    "group": group_of(answers[i]["calls"]), "ask": is_ask(answers[i]["calls"]),
                    "score": score.get("score") if isinstance(score, dict) else score})
    return out


def passes(row: dict, share: float, no_ask: bool = False) -> bool:
    return row["greedy_agrees"] and row["votes"] >= math.ceil(share * row["k"] - 1e-9) and not (no_ask and row["ask"])


SHARES = (1.0, 0.875, 0.75, 0.625, 0.5)
# the filters the gate tries, strictest first: (votes share, answers that end in an ask left out)
FILTERS = [(s, a) for s in SHARES for a in (True, False)]


def wilson_low(ok: int, n: int, z: float = 1.645) -> float:
    """Lower end of the 90% Wilson interval of ok / n."""
    if n == 0:
        return 0.0
    p = ok / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n)


def gate_table(sets: dict[str, list[dict]], precision: float, min_kept: int) -> tuple[list[str], dict]:
    """The precision of the pseudo labels at each threshold, per labelled set and group, and each group's choice."""
    lines = ["| set | group | requests | votes share >= | asks | kept | coverage | precision (score 1) | 90% low | mean score |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    ok_at = defaultdict(dict)  # group -> filter -> every set passes
    kept_at = defaultdict(Counter)  # group -> filter -> requests kept over the sets
    for name, rows in sets.items():
        for group in GROUPS:
            mine = [r for r in rows if r["group"] == group]
            if not mine:
                continue
            for share, no_ask in FILTERS:
                kept = [r for r in mine if passes(r, share, no_ask)]
                right = sum(r["score"] == 1.0 for r in kept)
                prec = right / len(kept) if kept else 0.0
                mean = sum(r["score"] for r in kept) / len(kept) if kept else 0.0
                good = len(kept) >= min_kept and prec >= precision
                key = (share, no_ask)
                ok_at[group][key] = ok_at[group].get(key, True) and good
                kept_at[group][key] += len(kept)
                lines.append(f"| {name} | {group} | {len(mine)} | {share:.3f} | {'left out' if no_ask else 'kept'} | {len(kept)} | "
                             f"{len(kept) / len(mine):.0%} | {prec:.1%} | {wilson_low(right, len(kept)):.1%} | {mean:.3f} |")
    choice = {}
    for group in GROUPS:
        fine = [f for f in FILTERS if ok_at[group].get(f)]
        # the filter every set of the group accepts that keeps the most requests
        best = max(fine, key=lambda f: kept_at[group][f]) if fine else None
        choice[group] = {"share": best[0], "no_ask": best[1]} if best else None
    return lines, choice


def load_greedy(path: str) -> dict[str, dict]:
    return {r["id"]: {"calls": r["tool_calls"], "state_hash": r.get("state_hash")} for r in read_jsonl(path)}


def fuzzy_for(data: str):
    split = Split.load(data)
    return Catalog.load(split.catalog_path).fuzzy_params


def cmd_gate(args) -> None:
    sets = {}
    for spec in args.set:
        name, rest = spec.split("=", 1)
        data, rollouts, greedy = rest.split(":")
        rows = list(read_jsonl(rollouts))
        assert all(r.get("measure") for r in rows), f"{rollouts}: the gate reads measurement rows (rollouts.py --measure)"
        sets[name] = requests(rows, load_greedy(greedy), fuzzy_for(data), args.k)
    lines, choice = gate_table(sets, args.precision, args.min_kept)
    head = [(f"# Pseudo-label gate: precision >= {args.precision:.0%} with >= {args.min_kept} kept requests on every set "
             "of the group"), "",
            ("A request is kept when the greedy answer agrees with the chosen sampled answer and the chosen answer has "
             "at least the given share of the votes. Precision = kept requests the chosen answer gets fully right."), ""]
    none = "no threshold reaches the gate: no pseudo label"
    said = lambda c: f"votes share >= {c['share']:.3f}" + (", answers ending in an ask left out" if c["no_ask"] else "")
    choice_lines = ["", "## Choice", ""] + [f"- {g}: " + (said(c) if c else none) for g, c in choice.items()]
    Path(args.out).write_text("\n".join(head + lines + choice_lines) + "\n", encoding="utf-8")
    Path(args.choice).write_text(json.dumps({"precision": args.precision, "min_kept": args.min_kept, "k": args.k,
                                             "share": choice}, indent=1), encoding="utf-8")
    print("\n".join(head + lines + choice_lines))


def cmd_select(args) -> None:
    choice = json.loads(Path(args.choice).read_text(encoding="utf-8"))
    rows = [r for r in read_jsonl(args.rollouts) if not r.get("error")]
    assert rows and all(r.get("messages") and not r.get("measure") for r in rows), \
        "select reads rows with the conversation (rollouts.py --unlabelled), never measurement rows"
    dev = {x.strip() for x in Path(args.dev_ids).read_text().splitlines() if x.strip()}
    assert not [r for r in rows if r["id"] in dev or r.get("source_id") in dev], "dev ids must not be used for training"
    reqs = requests(rows, load_greedy(args.greedy), fuzzy_for(args.data), choice.get("k"))
    by_key = {(r["id"], r["rollout"]): r for r in rows}
    counts = Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for q in reqs:
            rule = choice["share"].get(q["group"])
            counts[(q["group"], "requests")] += 1
            if rule is None or not passes(q, rule["share"], rule["no_ask"]):
                continue
            row = dict(by_key[(q["id"], q["rollout"])], source="pseudo", votes=q["votes"], k=q["k"])
            if not row.get("targets") or not row.get("complete"):
                counts[(q["group"], "incomplete")] += 1
                continue
            counts[(q["group"], "kept")] += 1
            counts[(q["group"], "ask")] += q["ask"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = [f"{g}: {counts[(g, 'kept')]} of {counts[(g, 'requests')]} requests kept (asks {counts[(g, 'ask')]}, "
              f"dropped as incomplete {counts[(g, 'incomplete')]}); filter {choice['share'].get(g)}" for g in GROUPS]
    print("\n".join(report))
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="precision of the pseudo labels on labelled sets, and the thresholds")
    g.add_argument("--set", nargs="+", required=True, metavar="NAME=DATA:ROLLOUTS:GREEDY_SUBMISSION",
                   help="a labelled split folder, its measurement rollouts and the greedy answers (submission.jsonl)")
    g.add_argument("--precision", type=float, default=0.95)
    g.add_argument("--min-kept", type=int, default=20)
    g.add_argument("--k", type=int, default=None, help="use only the first k rollouts of each request")
    g.add_argument("--out", required=True)
    g.add_argument("--choice", required=True)
    s = sub.add_parser("select", help="the pseudo-labelled trajectories of an unlabelled split")
    s.add_argument("--data", required=True)
    s.add_argument("--rollouts", required=True)
    s.add_argument("--greedy", required=True, help="the greedy answers of the same model (a submission file)")
    s.add_argument("--choice", required=True)
    s.add_argument("--dev-ids", default=str(Path(__file__).resolve().parents[1] / "eval/splits/train_dev.txt"))
    s.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.cmd == "gate":
        cmd_gate(args)
    else:
        cmd_select(args)


if __name__ == "__main__":
    main()
