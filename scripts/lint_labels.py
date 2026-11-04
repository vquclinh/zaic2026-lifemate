"""Checks that the gold labels of a split follow the organisers' conventions measured on train (notes of round 3), so
synthetic data teaches the same habits as the real labels. Run it on train first: what it reports there is the
baseline (the organisers' own exceptions), and a synthetic split should report no more than that.

    python scripts/lint_labels.py --split /content/data/train
    python scripts/lint_labels.py --split /content/synth/v4_gate --strict      # exit 1 on any error-level finding

Rules (error: never in a synthetic label; warn: rare in train, allowed):
  schema       error  a gold call is rejected by the split's runtime (unknown tool, missing or wrong parameter)
  replay       error  the gold calls do not give the recorded results or final state when run again
  noop         warn   a gold write that ran but changed nothing (done false)
  ask_last     error  sys.ask_missing_info is not the last call, or is called twice (217 of 217 in train)
  ask_one      error  an ask names no parameter, several, or one the asked tool does not have
  id_source    error  an ID argument (x-ref in the catalog) that no earlier result of the turn or the history shows
  from_source  error  a value whose description says "lấy từ <tool>" that the results of <tool> do not show
  from_unread  warn   such a value when <tool> was not called (train: an e-mail address dictated, 10 of 24)
  reread       warn   a read repeated in the turn although the history already returned the ID the write uses
  duplicate    warn   the same call (name and arguments) twice
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.dataset import Split  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402

ASK = "sys.ask_missing_info"
LEVEL = {"schema": "error", "replay": "error", "noop": "warn", "ask_last": "error", "ask_one": "error",
         "id_source": "error", "from_source": "error", "from_unread": "warn", "reread": "warn", "duplicate": "warn"}
FROM = re.compile(r"lấy từ (?:[^,;.]*? của )?([a-z_]+\.[a-z_]+)")


def leaves(obj, out=None) -> set:
    """Every scalar value inside a result, as text (IDs and names are compared as text)."""
    out = set() if out is None else out
    if isinstance(obj, dict):
        for v in obj.values():
            leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            leaves(v, out)
    elif obj is not None:
        out.add(str(obj))
    return out


class Catalog:
    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.tools = {t["name"]: t for a in data.get("apps", []) for t in a.get("tools", [])}

    def kind(self, name: str) -> str:
        return (self.tools.get(name) or {}).get("kind", "write")

    def params(self, name: str) -> dict:
        return ((self.tools.get(name) or {}).get("parameters") or {}).get("properties") or {}

    @staticmethod
    def xref(prop: dict) -> str | None:
        return prop.get("x-ref") or (prop.get("items") or {}).get("x-ref")

    @staticmethod
    def source(prop: dict) -> str | None:
        m = FROM.search(str(prop.get("description") or ""))
        return m.group(1) if m else None


def values(v) -> list[str]:
    return [str(x) for x in v] if isinstance(v, list) else [str(v)]


def lint_sample(sample: dict, catalog: Catalog, zaic) -> list[tuple[str, str]]:
    """[(rule, detail)] for one labelled sample."""
    found = []
    label = sample.get("label") or {}
    calls = label.get("tool_calls") or []
    results = label.get("tool_results") or []
    seen_calls = Counter(json.dumps([c.get("name"), c.get("arguments") or {}], sort_keys=True, ensure_ascii=False) for c in calls)
    found += [("duplicate", k) for k, n in seen_calls.items() if n > 1]

    # history: every result already shown, by tool
    hist_any, hist_by_tool = set(), defaultdict(set)
    for turn in sample.get("history") or []:
        if turn.get("role") != "assistant":
            continue
        hist_any |= leaves(turn.get("text"))
        for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
            got = leaves(r)
            hist_any |= got
            hist_by_tool[c.get("name")] |= got

    asks = [i for i, c in enumerate(calls) if c.get("name") == ASK]
    if asks and (len(asks) > 1 or asks[-1] != len(calls) - 1):
        found.append(("ask_last", f"ask at {asks} of {len(calls)} calls"))
    for i in asks:
        a = calls[i].get("arguments") or {}
        params = a.get("params") or []
        tool = a.get("tool_name")
        if len(params) != 1 or (tool in catalog.tools and params[0] not in catalog.params(tool)):
            found.append(("ask_one", f"{tool} {params}"))

    # replay on the sample's own state, with the split's runtime
    try:
        env = zaic.tool_env(sample["id"])
    except Exception as e:  # noqa: BLE001  (a missing environment is reported, not raised)
        return found + [("replay", f"no environment: {e}")]
    before = env.get_state()
    replayed = [env.call(c.get("name", ""), c.get("arguments") or {}) for c in calls]
    for c, r in zip(calls, replayed):
        if r.get("ok") is False:
            found.append(("schema", f"{c.get('name')}: {r.get('error')}"))
        elif r.get("done") is False and catalog.kind(c.get("name")) == "write":
            found.append(("noop", f"{c.get('name')}: {r.get('message')}"))
    if results and replayed != results:
        k = next(i for i, (a, b) in enumerate(zip(replayed, results)) if a != b) if len(replayed) == len(results) else -1
        found.append(("replay", f"result {k} differs" if k >= 0 else "a different number of results"))
    final = label.get("final_state")
    if final is not None:
        after = env.get_state()
        changed = {app: st for app, st in after.items() if st != before.get(app)}
        if json.loads(json.dumps(changed)) != json.loads(json.dumps(final)):
            found.append(("replay", "final state differs"))

    # where the values of each call come from
    turn_any, turn_by_tool = set(), defaultdict(set)
    for i, c in enumerate(calls):
        name, args = c.get("name"), c.get("arguments") or {}
        if name != ASK:
            props = catalog.params(name)
            for key, v in args.items():
                prop = props.get(key) or {}
                ref, src = catalog.xref(prop), catalog.source(prop)
                if ref:
                    missing = [x for x in values(v) if x not in turn_any and x not in hist_any]
                    if missing:
                        found.append(("id_source", f"{name}.{key}={missing}"))
                    elif catalog.kind(name) == "write" and all(x in hist_any and x in turn_any for x in values(v)):
                        found.append(("reread", f"{name}.{key}"))  # in the history, and read again in this turn
                if src and not ref:
                    pool = turn_by_tool[src] | hist_by_tool[src]
                    if pool and any(x not in pool for x in values(v)):
                        found.append(("from_source", f"{name}.{key}={v} not in {src}"))
                    elif not pool:
                        found.append(("from_unread", f"{name}.{key}: {src} not called"))
        if i < len(results):
            got = leaves(results[i])
            turn_any |= got
            turn_by_tool[name] |= got
    return found


def lint_split(split_dir: str | Path) -> dict:
    split = Split.load(split_dir)
    catalog = Catalog(split.catalog_path)
    zaic = load_zaic_tools(split.split_dir, split.name)
    per_rule, examples, bad = Counter(), defaultdict(list), set()
    for s in split.samples:
        if "label" not in s:
            continue
        for rule, detail in lint_sample(s, catalog, zaic):
            per_rule[rule] += 1
            if len(examples[rule]) < 8:
                examples[rule].append(f"{s['id']}: {detail}")
            if LEVEL[rule] == "error":
                bad.add(s["id"])
    n = sum("label" in s for s in split.samples)
    return {"split": str(split_dir), "samples": n, "samples_with_errors": len(bad), "error_ids": sorted(bad),
            "rules": {r: {"level": LEVEL[r], "count": per_rule.get(r, 0), "examples": examples.get(r, [])} for r in LEVEL}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", required=True)
    parser.add_argument("--out", default=None, help="write the reports here (json)")
    parser.add_argument("--strict", action="store_true", help="exit 1 when an error-level rule fires")
    args = parser.parse_args()
    reports = [lint_split(d) for d in args.split]
    for rep in reports:
        print(f"## {rep['split']}: {rep['samples']} samples, {rep['samples_with_errors']} with errors")
        for rule, r in rep["rules"].items():
            if r["count"]:
                print(f"  {r['level']:5s} {rule:12s} {r['count']:5d}   e.g. {r['examples'][0]}")
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.strict and any(rep["samples_with_errors"] for rep in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
