"""CPU gates for the training-free layers (round 11): how many points each layer could bring at most, measured on
finished dev and unseen runs before any layer is coded. No model is run; every changed answer is re-scored by
replaying its calls in a fresh ToolEnv of the same sample (the organisers' rule), so hash and F1 are exact.

Gates, per primary run (soup70, it12) and per set (dev, unseen):

  A  plan tracker     the agent stopped while a write tool of its own plan was never called. Counts, how many of
                      them miss exactly that tool in gold (fixable) or already score 1 (at risk), and the oracle
                      ceiling: the missing gold call of that tool added.
  B  ask when unsure  a write call whose ID argument (x-ref; variant: any required argument) differs between
                      answers of the same request (other adapters' greedy runs; for soup70 also its 4 sampled
                      answers of round 8). The answer is replaced by its calls before that write plus
                      sys.ask_missing_info(tool, [param]) and re-scored: real gains and real losses.
  C  answer vote      majority of the final call lists over several runs (ties: the primary), and the oracle.
  K  argument kinds   oracle per argument kind (datetime, date, time, number, fuzzy_text, id, enum, other): every
                      argument of that kind set to its gold value in the call matched to gold. A ceiling per layer
                      that would check that kind (layer 3: datetime and number; layer 4: fuzzy_text).
  F  fuzzy span       deployable form of layer 4: a fuzzy text argument replaced by the span of the heard request
                      closest to it (token F1 >= --span-min), re-scored on every sample (gains and losses).
  S  name snapping    guard.snap (off since round 2) replayed offline on the logged steps, re-scored.

    python scripts/layer_gates.py --data /content/data/train \
        --run soup70 dev runs/round7/dev_soup70 --run soup70 unseen runs/round7/unseen_soup70 \
        --run it12 dev runs/round10/dev_it12 --run it12 unseen runs/round10/unseen_it12 \
        --rollouts soup70 dev runs/round8/dev_rollouts.jsonl --primary soup70 it12 --out runs/round11/gates
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.guard.snapping import Snapper  # noqa: E402
from lifemate.io.catalog import ASK_TOOL, Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402
from lifemate.scoring.matching import _present, calls_match, token_f1  # noqa: E402
from lifemate.scoring.scorer import Scorer  # noqa: E402
from lifemate.scoring.taxonomy import _arg_kind  # noqa: E402

KINDS = ("datetime", "date", "time", "number", "fuzzy_text", "id", "enum", "other")


def canon(calls: list[dict]) -> str:
    return json.dumps([[c.get("name"), _present(c.get("arguments"))] for c in calls or []], ensure_ascii=False,
                      sort_keys=True)


def paired(diffs: list[float]) -> str:
    """Mean difference with a normal 95% interval (x100, points), and samples better / worse."""
    n = len(diffs) or 1
    m = sum(diffs) / n
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / max(1, n - 1))
    h = 1.96 * sd / math.sqrt(n)
    up, down = sum(d > 1e-9 for d in diffs), sum(d < -1e-9 for d in diffs)
    return f"{100 * m:+.2f} [{100 * (m - h):+.2f}, {100 * (m + h):+.2f}] ({up} up / {down} down)"


def short(diffs: list[float]) -> str:
    n = len(diffs) or 1
    return f"{100 * sum(diffs) / n:+.2f} ({sum(d > 1e-9 for d in diffs)}/{sum(d < -1e-9 for d in diffs)})"


class Run:
    def __init__(self, name: str, set_name: str, path: Path):
        self.name, self.set, self.path = name, set_name, path
        self.score = {r["id"]: r for r in read_jsonl(path / "scores.jsonl")}
        self.calls = {r["id"]: r.get("tool_calls") or [] for r in read_jsonl(path / "submission.jsonl")}
        self._logs: dict[str, dict] = {}

    def log(self, sid: str) -> dict:
        if sid not in self._logs:
            p = self.path / "logs" / f"{sid}.json"
            self._logs[sid] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        return self._logs[sid]


class Gates:
    def __init__(self, split: Split, span_min: float):
        self.catalog = Catalog.load(split.catalog_path)
        self.scorer = Scorer(load_zaic_tools(split.split_dir, split.name), self.catalog)
        self.samples = split.by_id()
        self.span_min = span_min
        self._cache: dict[tuple[str, str], float] = {}
        self.summary: dict[str, dict[str, str]] = defaultdict(dict)  # row -> column (set / primary) -> cell
        self.column = ""
        self.arg_errors: list[dict] = []  # every wrong argument of a wrong answer (arg_errors.jsonl)

    def note(self, row: str, diffs: list[float]) -> None:
        self.summary[row][self.column] = short(diffs)

    def rescore(self, sid: str, calls: list[dict]) -> float:
        key = (sid, canon(calls))
        if key not in self._cache:
            self._cache[key] = self.scorer.score(self.samples[sid], calls).score
        return self._cache[key]

    def gold(self, sid: str) -> list[dict]:
        return self.samples[sid]["label"]["tool_calls"]

    # -- A: plan tracker ----------------------------------------------------------------------
    def plan_tracker(self, run: Run, ids: list[str]) -> list[str]:
        rows = Counter()
        diffs = []
        examples = []
        for sid in ids:
            old = run.score[sid]["score"]
            trace = run.log(sid).get("trace") or {}
            plan = ((trace.get("plan") or {}).get("plan")) or {}
            new = old
            if plan.get("mode") == "act" and trace.get("stop_reason") == "stop":
                done = Counter(c.get("name") for c in run.calls[sid])
                planned = Counter(n for n in plan.get("calls") or [] if self.catalog.kind(n) == "write")
                undone = planned - done
                if undone:
                    rows["fires"] += 1
                    gold = self.gold(sid)
                    lacking = Counter(c["name"] for c in gold) - done
                    fixable = [n for n in undone if lacking.get(n)]
                    if old >= 1.0:
                        rows["fires on a correct answer (risk)"] += 1
                    elif fixable:
                        rows["fires where gold has that write and the answer lacks it (fixable)"] += 1
                        add = []
                        for n in fixable:
                            add += [c for c in gold if c["name"] == n][: lacking[n]]
                        new = max(old, self.rescore(sid, run.calls[sid] + add))
                        if len(examples) < 5:
                            examples.append(f"{sid}: planned {dict(undone)} not called, score {old:.2f} -> {new:.2f}")
                    else:
                        rows["fires, other (gold lacks that write too)"] += 1
            diffs.append(new - old)
        out = [f"- {k}: {v}" for k, v in rows.items()] or ["- never fires"]
        out.append(f"- oracle ceiling (fixable ones get the missing gold call): {paired(diffs)}")
        self.note("A plan tracker, oracle ceiling", diffs)
        out += [f"  - e.g. {e}" for e in examples]
        return out

    # -- B: ask when the answers disagree on an argument --------------------------------------
    def ask_when_unsure(self, run: Run, ids: list[str], others: dict[str, list[list[dict]]], any_required: bool,
                        min_share: float, remedy: str = "ask", row: str = "") -> list[str]:
        """others: id -> list of other answers (call lists). Fires when some other answer calls the same write tool
        with another value of the argument and the primary's value is held by less than min_share of the answers
        that call that tool."""
        diffs, fires, gold_asks, hits = [], 0, 0, Counter()
        for sid in ids:
            old = run.score[sid]["score"]
            calls = run.calls[sid]
            alts = others.get(sid) or []
            new = old
            for i, c in enumerate(calls):
                name = c.get("name", "")
                if self.catalog.kind(name) != "write" or name == ASK_TOOL:
                    continue
                params = (self.catalog.required_params(name) if any_required else list(self.catalog.ref_params(name)))
                args = c.get("arguments") or {}
                fired = None
                for p in params:
                    if p not in args:
                        continue
                    values = [args[p]]
                    nth = sum(1 for x in calls[:i] if x.get("name") == name)   # the same occurrence of the tool
                    for alt in alts:
                        same = [a for a in alt if a.get("name") == name]
                        if len(same) > nth:
                            values.append((same[nth].get("arguments") or {}).get(p))
                    if len(values) < 2:
                        continue
                    share = sum(v == args[p] for v in values) / len(values)
                    if share < min_share:
                        fired = (p, Counter(json.dumps(v, ensure_ascii=False, sort_keys=True) for v in values))
                        break
                if fired:
                    fires += 1
                    gold = self.gold(sid)
                    gold_asks += any(g["name"] == ASK_TOOL for g in gold)
                    p, votes = fired
                    if remedy == "ask":
                        ask = {"name": ASK_TOOL, "arguments": {"tool_name": name, "params": [p]}}
                        new = self.rescore(sid, calls[:i] + [ask])
                    else:  # the most frequent value among the answers (ties: the primary's)
                        top = max(votes.values())
                        mine = json.dumps(args[p], ensure_ascii=False, sort_keys=True)
                        pick = mine if votes[mine] == top else next(k for k, v in votes.items() if v == top)
                        fixed = copy.deepcopy(calls)
                        fixed[i]["arguments"][p] = json.loads(pick)
                        new = self.rescore(sid, fixed)
                    hits["gain" if new > old else "loss" if new < old else "same"] += 1
                    break
            diffs.append(new - old)
        if row:
            self.note(row, diffs)
        return [f"- fires on {fires} answers ({gold_asks} of them have an ask in gold): "
                f"{hits['gain']} better, {hits['loss']} worse, {hits['same']} unchanged; net {paired(diffs)}"]

    # -- C: vote over final answers -----------------------------------------------------------
    def vote(self, primary: Run, ids: list[str], pool: dict[str, list[tuple[list[dict], float]]],
             row: str = "") -> list[str]:
        """pool: id -> [(calls, score)] of the other answers; the primary's answer is added first."""
        diffs, odiffs = [], []
        for sid in ids:
            old = primary.score[sid]["score"]
            answers = [(primary.calls[sid], old)] + (pool.get(sid) or [])
            count = Counter(canon(a) for a, _ in answers)
            score_of = {}
            for a, s in answers:
                score_of.setdefault(canon(a), s)
            top = max(count.values())
            choice = canon(primary.calls[sid]) if count[canon(primary.calls[sid])] == top else \
                next(k for k, v in count.items() if v == top)
            diffs.append(score_of[choice] - old)
            odiffs.append(max(s for _, s in answers) - old)
        if row:
            self.note(row, diffs)
            self.note(row + ", oracle", odiffs)
        return [f"- majority vote (ties keep the primary): {paired(diffs)}",
                f"- oracle (best answer per request, needs labels): {paired(odiffs)}"]

    # -- K: oracle per argument kind ----------------------------------------------------------
    def _pairing(self, pred: list[dict], gold: list[dict]) -> list[tuple[int, dict]]:
        """Each predicted call with the gold call of the same name that shares most argument values."""
        used, out = set(), []
        for i, p in enumerate(pred):
            best, best_n = None, -1
            for j, g in enumerate(gold):
                if j in used or g.get("name") != p.get("name"):
                    continue
                pa, ga = _present(p.get("arguments")), _present(g.get("arguments"))
                n = sum(pa.get(k) == v for k, v in ga.items())
                if n > best_n:
                    best, best_n = j, n
            if best is not None:
                used.add(best)
                out.append((i, gold[best]))
        return out

    def kind_oracle(self, run: Run, ids: list[str]) -> list[str]:
        diffs = {k: [] for k in KINDS + ("all",)}
        wrong = Counter()
        for sid in ids:
            old = run.score[sid]["score"]
            pred, gold = run.calls[sid], self.gold(sid)
            fixed = {k: copy.deepcopy(pred) for k in KINDS + ("all",)}
            touched = set()
            if old < 1.0:
                for i, g in self._pairing(pred, gold):
                    name = g["name"]
                    fuzzy = self.catalog.fuzzy_params(name)
                    pa, ga = _present(pred[i].get("arguments")), _present(g.get("arguments"))
                    for key in set(pa) | set(ga):
                        pv, gv = pa.get(key), ga.get(key)
                        if calls_match({"name": name, "arguments": {key: pv} if pv is not None else {}},
                                       {"name": name, "arguments": {key: gv} if gv is not None else {}}, fuzzy):
                            continue
                        kind = _arg_kind(self.catalog, name, key, gv if gv is not None else pv)
                        log = run.log(sid)
                        self.arg_errors.append({
                            "set": run.set, "run": run.name, "id": sid, "score": old, "kind": kind,
                            "arg": f"{name}.{key}", "pred": pv, "gold": gv,
                            "now": (self.samples[sid].get("context") or {}).get("current_time"),
                            "heard": ((log.get("transcripts") or {}).get("final_nbest") or [None])[0],
                            "plan_request": (((log.get("trace") or {}).get("plan") or {}).get("plan") or {}).get(
                                "request"),
                            "results": [s.get("result") for s in ((log.get("trace") or {}).get("steps") or [])
                                        if s.get("kind") == "call" and "result" in s]})
                        for k in (kind, "all"):
                            args = fixed[k][i].setdefault("arguments", {})
                            if gv is None:
                                args.pop(key, None)
                            else:
                                args[key] = gv
                            touched.add(k)
            for k in KINDS + ("all",):
                new = max(old, self.rescore(sid, fixed[k])) if k in touched else old
                diffs[k].append(new - old)
                wrong[k] += k in touched
        for k in ("datetime", "number", "fuzzy_text", "id", "all"):
            self.note(f"K oracle: perfect {k} arguments", diffs[k])
        return [f"- {k}: wrong in {wrong[k]} answers; perfect {k} arguments would give {paired(diffs[k])}"
                for k in KINDS + ("all",) if wrong[k]]

    # -- F: fuzzy argument -> closest span of the heard request -------------------------------
    def fuzzy_span(self, run: Run, ids: list[str]) -> list[str]:
        diffs, changed = [], 0
        for sid in ids:
            old = run.score[sid]["score"]
            heard = ((run.log(sid).get("transcripts") or {}).get("final_nbest") or [""])[0].split()
            calls = copy.deepcopy(run.calls[sid])
            touched = False
            for c in calls:
                for key in self.catalog.fuzzy_params(c.get("name", "")):
                    v = (c.get("arguments") or {}).get(key)
                    if not isinstance(v, str) or not v.strip() or not heard:
                        continue
                    n = len(v.split())
                    best, best_f = None, 0.0
                    for length in range(max(1, n - 2), n + 3):
                        for s in range(0, max(1, len(heard) - length + 1)):
                            span = " ".join(heard[s:s + length]).strip(" ,.?!")
                            f = token_f1(span, v)
                            if f > best_f:
                                best, best_f = span, f
                    if best and best != v and best_f >= self.span_min:
                        c["arguments"][key] = best
                        touched = True
            new = self.rescore(sid, calls) if touched else old
            changed += touched
            diffs.append(new - old)
        self.note("F fuzzy text -> closest heard span", diffs)
        return [f"- changes {changed} answers; net {paired(diffs)}"]

    # -- R: calendar end set to its documented default -------------------------------------
    def end_default(self, run: Run, ids: list[str]) -> list[str]:
        """calendar.create_event without `end`: write end = start + 1 hour, the default the catalog documents. The
        environment stores the same event either way, so only the call matching changes (gold writes end 27 times in
        train and leaves it out 12 times)."""
        diffs, changed = [], 0
        for sid in ids:
            old = run.score[sid]["score"]
            calls = copy.deepcopy(run.calls[sid])
            touched = False
            for c in calls:
                a = c.get("arguments") or {}
                if c.get("name") == "calendar.create_event" and a.get("start") and not a.get("end"):
                    try:
                        a["end"] = (datetime.fromisoformat(a["start"]) + timedelta(hours=1)).isoformat()
                        touched = True
                    except ValueError:
                        pass
            new = self.rescore(sid, calls) if touched else old
            changed += touched
            diffs.append(new - old)
        self.note("R calendar end = start + 1 h when missing", diffs)
        return [f"- changes {changed} answers; net {paired(diffs)}"]

    # -- S: name snapping replayed on the logged steps ----------------------------------------
    def snapping(self, run: Run, ids: list[str], ratio: float) -> list[str]:
        diffs, changed, skipped = [], 0, 0
        for sid in ids:
            old = run.score[sid]["score"]
            steps = ((run.log(sid).get("trace") or {}).get("steps")) or []
            executed = [{"name": s["name"], "arguments": s.get("arguments") or {}} for s in steps
                        if s.get("kind") == "call" and "result" in s]
            if canon(executed) != canon(run.calls[sid]):
                skipped += 1
                diffs.append(0.0)
                continue
            snapper = Snapper.from_sample(self.samples[sid], ratio)
            new_calls, touched = [], False
            for s in steps:
                if s.get("kind") != "call" or "result" not in s:
                    continue
                call = {"name": s["name"], "arguments": s.get("arguments") or {}}
                snapped, ch = snapper.snap_call(self.catalog, call)
                touched |= bool(ch)
                new_calls.append(snapped)
                snapper.add(snapped.get("arguments") or {})
                snapper.add(s["result"])
            new = self.rescore(sid, new_calls) if touched else old
            changed += touched
            diffs.append(new - old)
        self.note("S guard.snap", diffs)
        return [f"- snaps {changed} answers ({skipped} logs not comparable, left as they are); net {paired(diffs)}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "SET", "DIR"))
    ap.add_argument("--rollouts", nargs=3, action="append", default=[], metavar=("NAME", "SET", "JSONL"),
                    help="sampled answers of run NAME (scripts/rollouts.py --measure)")
    ap.add_argument("--primary", nargs="+", required=True)
    ap.add_argument("--span-min", type=float, default=0.5)
    ap.add_argument("--snap-ratio", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gates = Gates(Split.load(args.data), args.span_min)
    runs: dict[str, dict[str, Run]] = defaultdict(dict)
    for name, set_name, d in args.run:
        runs[set_name][name] = Run(name, set_name, Path(d))
    rollouts: dict[tuple[str, str], dict[str, list[tuple[list[dict], float]]]] = {}
    for name, set_name, path in args.rollouts:
        by = defaultdict(list)
        for r in read_jsonl(path):
            if not r.get("error"):
                sc = r["score"]  # rollouts.py --measure writes the whole SampleScore dict
                by[r.get("source_id") or r["id"]].append((r.get("calls") or [], float(sc["score"] if isinstance(sc, dict) else sc)))
        rollouts[(name, set_name)] = by

    lines = ["# Layer gates (CPU, re-scored by replay)", "",
             "Points are x100 on the set (mean change per request), with a paired 95% interval and the number of "
             "requests that get better / worse. A layer is worth coding when its realistic form is above zero on "
             "dev and unseen; an oracle line is only a ceiling.", ""]
    for set_name, by_name in runs.items():
        for pname in args.primary:
            if pname not in by_name:
                continue
            p = by_name[pname]
            ids = [i for i in p.score if i in p.calls and i in gates.samples]
            others = {n: r for n, r in by_name.items() if n != pname}
            print(f"[{set_name} / {pname}] {len(ids)} requests, other runs: {sorted(others)}", flush=True)
            base = sum(p.score[i]["score"] for i in ids) / len(ids)
            gates.column = f"{set_name} {pname}"
            lines += [f"## {set_name} · {pname} ({len(ids)} requests, score {base:.4f}; other runs: "
                      f"{', '.join(sorted(others)) or 'none'})", ""]

            lines += ["### A · plan tracker (stopped with a planned write not called)"] + gates.plan_tracker(p, ids)

            lines += ["", "### B · ask when the answers disagree on a write argument"]
            sources = {}
            if others:
                sources["other runs (greedy)"] = {i: [r.calls.get(i) or [] for r in others.values()] for i in ids}
            own = rollouts.get((pname, set_name))
            if own:
                sources[f"{pname}'s sampled answers"] = {i: [c for c, _ in own.get(i, [])] for i in ids}
            if others and own:
                sources["both"] = {i: sources["other runs (greedy)"][i] + sources[f"{pname}'s sampled answers"][i]
                                   for i in ids}
            for label, alts in sources.items():
                for any_req, tag in ((False, "ID arguments"), (True, "any required argument")):
                    for share in (0.5, 1.0):
                        rule = "primary's value in under half" if share == 0.5 else "any other value"
                        lines += [f"- {label}, {tag}, fires when {rule}:"]
                        row = f"B {label}, {tag}, {'under half' if share == 0.5 else 'any other'}"
                        lines += ["  - ask instead: " + x[2:] for x in gates.ask_when_unsure(
                            p, ids, alts, any_req, share, "ask", row + ": ask")]
                        if share == 0.5:
                            lines += ["  - majority value instead: " + x[2:] for x in gates.ask_when_unsure(
                                p, ids, alts, any_req, share, "majority", row + ": majority value")]
            if not sources:
                lines += ["- no other answers given"]

            lines += ["", "### C · vote over final answers"]
            names = sorted(others)
            for k in range(1, len(names) + 1):
                for group in itertools.combinations(names, k):
                    pool = {i: [(others[n].calls.get(i) or [], others[n].score[i]["score"]) for n in group
                                if i in others[n].score] for i in ids}
                    lines += [f"- runs {', '.join((pname,) + group)}:"] + [
                        "  " + x for x in gates.vote(p, ids, pool, f"C vote with {len(group)} other run(s)"
                                                     if len(group) == len(names) else "")]
            if own:
                pool = {i: own.get(i, []) for i in ids}
                lines += [f"- {pname} greedy + its sampled answers (self-consistency):"]
                lines += ["  " + x for x in gates.vote(p, ids, pool, "C self-consistency (greedy + samples)")]

            lines += ["", "### K · oracle per argument kind (ceiling of a checker for that kind)"]
            lines += gates.kind_oracle(p, ids) or ["- no wrong arguments"]
            lines += ["", f"### F · fuzzy text set to the closest span of the heard request (F1 >= {args.span_min})"]
            lines += gates.fuzzy_span(p, ids)
            lines += ["", "### R · calendar.create_event end = start + 1 h when missing"] + gates.end_default(p, ids)
            lines += ["", f"### S · guard.snap replayed offline (ratio {args.snap_ratio})"]
            lines += gates.snapping(p, ids, args.snap_ratio)
            lines += [""]

    cols = [f"{s} {n}" for n in args.primary for s in runs if n in runs[s]]
    table = ["## Summary (points x100, mean change per request; better/worse requests)", "",
             "| layer | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for row, cells in gates.summary.items():
        table.append(f"| {row} | " + " | ".join(cells.get(c, "-") for c in cols) + " |")
    lines[4:4] = table + [""]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "arg_errors.jsonl", "w", encoding="utf-8") as f:  # train labels: never commit or share outside
        for row in gates.arg_errors:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
