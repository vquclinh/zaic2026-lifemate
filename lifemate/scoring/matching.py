"""Call matching as described by the organisers.

A submitted call matches a gold call when the tool name is the same, every non-fuzzy argument is identical, and every
fuzzy argument (`x-match: fuzzy`) has token-F1 > 0.6 after lowercasing and Unicode NFC. Each call matches at most one
call and order is ignored, so the number of matches is a maximum bipartite matching.

The official tokenisation for token-F1 and the handling of empty optional arguments are not published. We use
whitespace tokens by default (`alnum` mirrors the zaic_tools search tokeniser for a sensitivity check) and treat an
empty value (None, "", [], {}) as an absent argument, the same rule zaic_tools applies when validating.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

EMPTY = (None, "", [], {})
FUZZY_THRESHOLD = 0.6


def _tokens(text, mode: str) -> list[str]:
    s = unicodedata.normalize("NFC", str(text)).lower()
    if mode == "alnum":
        return re.findall(r"[^\W_]+", s)
    return s.split()


def token_f1(pred, gold, mode: str = "whitespace") -> float:
    p, g = _tokens(pred, mode), _tokens(gold, mode)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def _same_value(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def _present(args: dict | None) -> dict:
    return {k: v for k, v in (args or {}).items() if v not in EMPTY}


def calls_match(pred: dict, gold: dict, fuzzy_keys: set[str], mode: str = "whitespace") -> bool:
    if pred.get("name") != gold.get("name"):
        return False
    pa, ga = _present(pred.get("arguments")), _present(gold.get("arguments"))
    if set(pa) != set(ga):
        return False
    for key, gv in ga.items():
        pv = pa[key]
        if key in fuzzy_keys and isinstance(gv, str) and isinstance(pv, str):
            if token_f1(pv, gv, mode) <= FUZZY_THRESHOLD:
                return False
        elif not _same_value(pv, gv):
            return False
    return True


def match_calls(pred: list[dict], gold: list[dict], fuzzy_of, mode: str = "whitespace") -> list[tuple[int, int]]:
    """Maximum bipartite matching between submitted and gold calls. `fuzzy_of(name)` gives the fuzzy keys of a tool.
    Returns (pred_index, gold_index) pairs."""
    adj = [[j for j, g in enumerate(gold) if calls_match(p, g, fuzzy_of(g.get("name")), mode)] for p in pred]
    owner: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(pred)):
        augment(i, set())
    return sorted((i, j) for j, i in owner.items())
