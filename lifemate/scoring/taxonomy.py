"""Error taxonomy: one primary category per sample, so that error reports say where points are lost.

Categories, checked in this order (the first that applies is the primary one):

    ok                score 1
    acted_on_empty    gold is empty (out of scope / withdrawn) but calls were made
    no_action         gold has calls, none were made
    rejected          at least one submitted call was rejected by the schema (always unmatched)
    ask_decision      exactly one of gold / prediction contains sys.ask_missing_info
    ask_target        both ask, but for another tool or parameter
    wrong_tool        the multisets of tool names differ (missing or extra tools)
    wrong_args        same tool names, but some call's arguments differ; the sub-type names the first differing
                      argument kind: id (x-ref), datetime, date, time, fuzzy_text, enum, number, other
    hash_only         every call matched but the final state differs (order of writes)
"""
from __future__ import annotations

import re
from collections import Counter

from ..io.catalog import ASK_TOOL, Catalog
from .matching import _present, calls_match, match_calls

_DT = re.compile(r"^\d{4}-\d{2}-\d{2}T")
_D = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_T = re.compile(r"^\d{1,2}:\d{2}$")


def _arg_kind(catalog: Catalog, name: str, key: str, value) -> str:
    spec = next((p.spec for p in catalog.params(name) if p.name == key), {})
    if spec.get("x-ref"):
        return "id"
    if spec.get("x-match") == "fuzzy":
        return "fuzzy_text"
    if "enum" in spec:
        return "enum"
    if isinstance(value, bool) or spec.get("type") == "boolean":
        return "other"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        if _DT.match(value):
            return "datetime"
        if _D.match(value):
            return "date"
        if _T.match(value):
            return "time"
    return "other"


def _first_arg_difference(catalog: Catalog, pred: list[dict], gold: list[dict]) -> str:
    fuzzy_of = catalog.fuzzy_params
    by_name: dict[str, list[dict]] = {}
    for p in pred:
        by_name.setdefault(p.get("name"), []).append(p)
    for g in gold:
        candidates = by_name.get(g.get("name")) or []
        if any(calls_match(p, g, fuzzy_of(g["name"])) for p in candidates):
            continue
        if not candidates:
            continue
        ga, pa = _present(g.get("arguments")), _present(candidates[0].get("arguments"))
        for key in list(ga) + [k for k in pa if k not in ga]:
            if key not in pa or key not in ga:
                return "missing_or_extra_arg"
            if not calls_match({"name": g["name"], "arguments": {key: pa[key]}},
                               {"name": g["name"], "arguments": {key: ga[key]}}, fuzzy_of(g["name"])):
                return _arg_kind(catalog, g["name"], key, ga[key])
    return "other"


def classify(sample: dict, pred_calls: list[dict], score, catalog: Catalog, rejected: int = 0) -> tuple[str, str]:
    """(primary category, sub-type) of one sample. `score` is its SampleScore."""
    gold = (sample.get("label") or {}).get("tool_calls") or []
    if score.score >= 1.0:
        return "ok", ""
    if not gold:
        return "acted_on_empty", (pred_calls[0].get("name", "") if pred_calls else "")
    if not pred_calls:
        return "no_action", ""
    if rejected:
        return "rejected", ""
    g_ask = [c for c in gold if c.get("name") == ASK_TOOL]
    p_ask = [c for c in pred_calls if c.get("name") == ASK_TOOL]
    if bool(g_ask) != bool(p_ask):
        return "ask_decision", "asked" if p_ask else "did_not_ask"
    if g_ask and not any(calls_match(p, g_ask[0], set()) for p in p_ask):
        return "ask_target", ""
    if Counter(c.get("name") for c in gold) != Counter(c.get("name") for c in pred_calls):
        missing = Counter(c.get("name") for c in gold) - Counter(c.get("name") for c in pred_calls)
        return "wrong_tool", "missing" if missing else "extra"
    if len(match_calls(pred_calls, gold, catalog.fuzzy_params)) < len(gold):
        return "wrong_args", _first_arg_difference(catalog, pred_calls, gold)
    return "hash_only", ""


def report(rows: list[dict]) -> dict:
    """rows: {"category", "subtype", "score", "f1"}. Count and points lost per category."""
    out: dict[str, dict] = {}
    n = len(rows) or 1
    for r in rows:
        c = out.setdefault(r["category"], {"samples": 0, "points_lost": 0.0, "subtypes": Counter()})
        c["samples"] += 1
        c["points_lost"] += (1.0 - r["score"]) / n
        if r.get("subtype"):
            c["subtypes"][r["subtype"]] += 1
    for c in out.values():
        c["subtypes"] = dict(c["subtypes"].most_common())
        c["points_lost"] = round(c["points_lost"], 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["points_lost"]))
