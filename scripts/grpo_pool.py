"""Round 26, proposal A3: a GRPO pool at the proportions of the real requests.

Round 24's pool (every mixed request of four gates, runs/round24/pool24c.json) followed what the gates happened to
find: contacts calls in 53% of it (11% of the dev answers it12 gets wrong), one weather-branch family 24% (3.7% of the
train requests), travel 2% (about 11% of the public test). Its mean reward went from 0.75 to 0.94 and dev and unseen
did not move. Here the candidates are gated the same way (k sampled answers of the starting adapter, scripts/rollouts.py
--measure; only requests whose answers score differently give GRPO a signal) and the pool is drawn from the mixed ones
with quotas:

- the app group of a request (the catalog "group" of the first app its gold calls use; "ask_only" when the gold only
  asks) has a target share: the mean of its share in the real train requests (gold of train_fit_clean) and in the
  public test (the system's own answers, counted per group only) -- `targets`;
- a family (the sequence of tool names of the gold) is at most --family-cap of the pool, and one source request (with
  its swapped copies) gives at most --source-cap requests;
- requests whose gold ends in an ask are at most the target ask share (also from `targets`);
- inside a group, the requests whose answers split nearest to half right come first (the largest GRPO signal).

A swapped copy takes the gold, family and group of its source request (--base: the split the sources are in), because
a renamed world changes the tool names but not what the request asks for. A quota a group cannot fill goes to the
other groups in proportion to their targets.

    python scripts/grpo_pool.py targets --real <train dir>:<ids file> --answers <submission.jsonl> \
        --catalog <catalog.json> ... --out targets.json
    python scripts/grpo_pool.py select --rollouts gate.jsonl ... --split <dir> ... --base <train dir> \
        --targets targets.json --size 1024 --out pool.json --report report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.catalog import ASK_TOOL  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402

ASK_ONLY = "ask_only"


def group_map(*catalogs: dict) -> dict[str, str]:
    """Tool name -> app group, over the catalogs given (a later catalog does not override an earlier one)."""
    out: dict[str, str] = {}
    for cat in catalogs:
        for app in cat.get("apps", []):
            for tool in app.get("tools", []):
                name = tool["name"] if isinstance(tool, dict) else tool
                out.setdefault(name, app.get("group") or app["id"])
    return out


def group_of(calls: list[dict], groups: dict[str, str]) -> str:
    """The group of the first app the calls use; ASK_ONLY when they only ask (or are empty)."""
    for c in calls:
        if c["name"].startswith("sys."):
            continue
        return groups.get(c["name"], c["name"].split(".")[0])
    return ASK_ONLY


def family_of(calls: list[dict]) -> str:
    return ">".join(c["name"] for c in calls) or "(none)"


def ends_in_ask(calls: list[dict]) -> bool:
    return bool(calls) and calls[-1]["name"] == ASK_TOOL


def shares(call_lists: list[list[dict]], groups: dict[str, str]) -> tuple[dict[str, float], float]:
    """(share of requests per group, share of requests whose calls end in an ask)."""
    n = max(1, len(call_lists))
    count = Counter(group_of(c, groups) for c in call_lists)
    return {g: v / n for g, v in sorted(count.items())}, sum(ends_in_ask(c) for c in call_lists) / n


def blend(a: dict[str, float], b: dict[str, float], weight_b: float) -> dict[str, float]:
    keys = sorted(set(a) | set(b))
    mixed = {k: (1 - weight_b) * a.get(k, 0.0) + weight_b * b.get(k, 0.0) for k in keys}
    total = sum(mixed.values()) or 1.0
    return {k: v / total for k, v in mixed.items()}


def _order_key(seed: int, cand: dict) -> tuple[float, str]:
    """Nearest to half right first; ties in a fixed random order."""
    h = hashlib.sha1(f"{seed}:{cand['split']}:{cand['id']}".encode()).hexdigest()
    return abs(cand["mean"] - 0.5), h


def draw(cands: list[dict], target: dict[str, float], size: int, family_cap: float, source_cap: int,
         ask_share: float | None, seed: int = 26, max_over: float | None = 1.5) -> list[dict]:
    """The pool: each round splits the places left among the groups that still have requests, in proportion to their
    targets (largest remainders), so the shortfall of a group goes to the others, but no group gets more than
    max_over x its target share of `size` (the pool then comes out smaller than `size` rather than lean on the groups
    that happen to have many mixed requests). At most family_cap x size requests per family, source_cap per source
    and ask_share x size answers ending in an ask. A request a cap turns away stays out (the counts only grow)."""
    fam_max = max(1, math.floor(family_cap * size))
    ask_max = size if ask_share is None else max(0, round(ask_share * size))
    by_group: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        by_group[c["group"]].append(c)
    for items in by_group.values():
        items.sort(key=lambda c: _order_key(seed, c))
    weights = {g: target.get(g, 0.0) for g in by_group}
    if not any(weights.values()):
        weights = {g: 1.0 for g in by_group}
    most = {g: size if max_over is None else math.ceil(max_over * weights[g] / sum(weights.values()) * size - 1e-9)
            for g in by_group}
    have = Counter()  # group -> requests taken
    nxt = Counter()   # group -> index of its next candidate
    taken: list[dict] = []
    fam, src = Counter(), Counter()
    asks = 0
    open_groups = sorted(g for g in by_group if weights[g] > 0)
    while len(taken) < size and open_groups:
        left = size - len(taken)
        total = sum(weights[g] for g in open_groups)
        raw = {g: left * weights[g] / total for g in open_groups}
        quota = {g: math.floor(raw[g]) for g in open_groups}
        for g in sorted(open_groups, key=lambda g: (math.floor(raw[g]) - raw[g], g))[:left - sum(quota.values())]:
            quota[g] += 1
        progress = False
        for g in list(open_groups):
            got, items = 0, by_group[g]
            while got < quota[g] and nxt[g] < len(items) and have[g] < most[g]:
                c = items[nxt[g]]
                nxt[g] += 1
                if fam[c["family"]] >= fam_max or src[c["source"]] >= source_cap or (c["ask"] and asks >= ask_max):
                    continue
                taken.append(c)
                fam[c["family"]] += 1
                src[c["source"]] += 1
                asks += c["ask"]
                have[g] += 1
                got += 1
            progress |= got > 0
            if nxt[g] >= len(items) or have[g] >= most[g]:
                open_groups.remove(g)
        if not progress:
            break
    return taken


def draw_fitted(cands: list[dict], target: dict[str, float], size: int, family_cap: float, source_cap: int,
                ask_share: float | None, seed: int = 26, max_over: float | None = 1.5) -> list[dict]:
    """`draw` at the largest size up to `size` it can fill: when the groups' limits leave the pool short, it is drawn
    again at the size it reached, so the limits hold for the pool as it comes out."""
    pool = draw(cands, target, size, family_cap, source_cap, ask_share, seed, max_over)
    while 0 < len(pool) < size:
        size = len(pool)
        pool = draw(cands, target, size, family_cap, source_cap, ask_share, seed, max_over)
    return pool


def candidates(rollouts: list[dict], splits: dict[str, Split], base: Split | None, groups_of_split: dict[str, dict]
               ) -> list[dict]:
    """One row per gated request with a score spread: its split, id, source, gold group and family, mean score."""
    scores: dict[tuple[str, str], list[float]] = defaultdict(list)
    source: dict[tuple[str, str], str] = {}
    for r in rollouts:
        if r.get("error"):
            continue
        s = r["score"]["score"] if isinstance(r["score"], dict) else r["score"]
        key = (r.get("split") or "?", r["id"])
        scores[key].append(float(s))
        source[key] = r.get("source_id") or r["id"]
    base_rows = base.by_id() if base else {}
    rows_of = {name: sp.by_id() for name, sp in splits.items()}
    out = []
    for (split, sid), vals in sorted(scores.items()):
        src = source[(split, sid)]
        if src in base_rows:   # the request itself or a swapped copy of a base request: the base gold says what it asks
            gold, groups = base_rows[src]["label"]["tool_calls"], groups_of_split[base.name]
        else:
            if split not in rows_of:
                raise SystemExit(f"rollouts of split {split!r}, which no --split folder holds")
            gold, groups = rows_of[split][sid]["label"]["tool_calls"], groups_of_split[split]
        out.append({"split": split, "id": sid, "source": src, "k": len(vals), "mean": sum(vals) / len(vals),
                    "mixed": max(vals) - min(vals) > 1e-9, "group": group_of(gold, groups), "family": family_of(gold),
                    "ask": ends_in_ask(gold)})
    return out


def report(cands: list[dict], pool: list[dict], target: dict[str, float], ask_share: float | None, size: int,
           family_cap: float, source_cap: int, max_over: float | None = 1.5) -> list[str]:
    mixed = [c for c in cands if c["mixed"]]
    n = max(1, len(pool))
    lines = [(f"# GRPO pool at real proportions: {len(pool)} of {len(mixed)} mixed requests "
              f"({len(cands)} gated); asked for {size}"), "",
             "| group | target | gated | mixed | pool | pool share | note |", "|---|---|---|---|---|---|---|"]
    gated, mx, pl = Counter(c["group"] for c in cands), Counter(c["group"] for c in mixed), Counter(c["group"] for c in pool)
    for g in sorted(set(target) | set(gated), key=lambda g: -target.get(g, 0.0)):
        share, want = pl[g] / n, target.get(g, 0.0)
        note = ("short: more candidates of this group would help" if share < want / 1.5 else
                "over" if max_over and pl[g] > math.ceil(max_over * want * n - 1e-9) else "")
        lines.append(f"| {g} | {want:.1%} | {gated[g]} | {mx[g]} | {pl[g]} | {share:.1%} | {note} |")
    fam = Counter(c["family"] for c in pool)
    src = Counter(c["source"] for c in pool)
    split = Counter(c["split"] for c in pool)
    top = fam.most_common(1)[0] if fam else ("-", 0)
    want_ask = "none" if ask_share is None else f"{ask_share:.1%}"
    lines += ["", (f"- answers ending in an ask: {sum(c['ask'] for c in pool) / n:.1%} (target {want_ask}; "
                   f"among the mixed {sum(c['ask'] for c in mixed) / max(1, len(mixed)):.1%})"),
              f"- families: {len(fam)}; largest {top[1] / n:.1%} of the pool (cap {family_cap:.1%})",
              f"- source requests: {len(src)}; most from one source {max(src.values(), default=0)} (cap {source_cap})",
              (f"- mean score of the starting adapter on the pool: {sum(c['mean'] for c in pool) / n:.3f} "
               f"(all mixed {sum(c['mean'] for c in mixed) / max(1, len(mixed)):.3f})"),
              "- per split: " + ", ".join(f"{k} {v}" for k, v in sorted(split.items()))]
    return lines


def load_catalog(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_targets(args) -> None:
    groups = group_map(*(load_catalog(p) for p in args.catalog))
    real_dir, ids_file = args.real.rsplit(":", 1)
    ids = {x.strip() for x in Path(ids_file).read_text().splitlines() if x.strip()}
    real = [s["label"]["tool_calls"] for s in Split.load(real_dir).samples if s["id"] in ids]
    answers = [r["tool_calls"] for r in read_jsonl(args.answers)]
    real_s, real_ask = shares(real, groups)
    pub_s, pub_ask = shares(answers, groups)
    target = blend(real_s, pub_s, args.public_weight)
    ask = (1 - args.public_weight) * real_ask + args.public_weight * pub_ask
    out = {"public_weight": args.public_weight, "groups": target, "ask": ask, "real": real_s, "real_ask": real_ask,
           "public": pub_s, "public_ask": pub_ask, "real_requests": len(real), "public_requests": len(answers)}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("| group | real train | public (own answers) | target |\n|---|---|---|---|")
    for g in sorted(target, key=lambda g: -target[g]):
        print(f"| {g} | {real_s.get(g, 0):.1%} | {pub_s.get(g, 0):.1%} | {target[g]:.1%} |")
    print(f"| answers ending in an ask | {real_ask:.1%} | {pub_ask:.1%} | {ask:.1%} |")


def cmd_select(args) -> None:
    target = json.loads(Path(args.targets).read_text(encoding="utf-8"))
    splits = {sp.name: sp for sp in (Split.load(d) for d in args.split)}
    base = Split.load(args.base) if args.base else None
    if base:
        splits.setdefault(base.name, base)
    groups_of_split = {name: group_map(load_catalog(sp.catalog_path), *(load_catalog(p) for p in args.catalog))
                       for name, sp in splits.items()}
    rows = []
    for p in args.rollouts:
        rows += read_jsonl(p)
    assert all(r.get("measure") for r in rows), "the pool reads gate rows (rollouts.py --measure)"
    cands = candidates(rows, splits, base, groups_of_split)
    ask = None if args.no_ask_cap else target["ask"]
    over = None if args.max_over <= 0 else args.max_over
    pool = draw_fitted([c for c in cands if c["mixed"]], target["groups"], args.size, args.family_cap, args.source_cap, ask,
                args.seed, over)
    lines = report(cands, pool, target["groups"], ask, args.size, args.family_cap, args.source_cap, over)
    out: dict[str, list[str]] = defaultdict(list)
    for c in pool:
        out[c["split"]].append(c["id"])
    Path(args.out).write_text(json.dumps({k: sorted(v) for k, v in sorted(out.items())}, indent=1), encoding="utf-8")
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets", help="target share of each app group: real train requests and the public answers")
    t.add_argument("--real", required=True, metavar="SPLIT_DIR:IDS_FILE")
    t.add_argument("--answers", required=True, help="a submission file of the public test (own answers)")
    t.add_argument("--catalog", nargs="+", required=True)
    t.add_argument("--public-weight", type=float, default=0.5)
    t.add_argument("--out", required=True)
    s = sub.add_parser("select", help="the pool from the gate rollouts")
    s.add_argument("--rollouts", nargs="+", required=True)
    s.add_argument("--split", nargs="+", required=True, help="the split folders the gated requests come from")
    s.add_argument("--base", default=None, help="the split the source requests of swapped copies are in (train)")
    s.add_argument("--catalog", nargs="*", default=[], help="more catalogs for app groups (e.g. the public test's)")
    s.add_argument("--targets", required=True)
    s.add_argument("--size", type=int, default=1024)
    s.add_argument("--family-cap", type=float, default=0.03)
    s.add_argument("--source-cap", type=int, default=3)
    s.add_argument("--no-ask-cap", action="store_true")
    s.add_argument("--max-over", type=float, default=1.5,
                   help="no group above this many times its target share of --size (0: no limit)")
    s.add_argument("--seed", type=int, default=26)
    s.add_argument("--out", required=True)
    s.add_argument("--report", required=True)
    args = parser.parse_args()
    cmd_targets(args) if args.cmd == "targets" else cmd_select(args)


if __name__ == "__main__":
    main()
