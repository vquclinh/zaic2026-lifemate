"""Choosing one action among several decoded candidates (upgrade U1 of the architecture review).

Recipe, following the evidence collected in the review:
- sampling several outputs and taking the majority beats debate and self-reflection at equal compute
  (Li et al., TMLR 2024; Smit et al., ICML 2024);
- voting alone can hurt small models on hard items, so candidates are first filtered by an external check (our guard),
  and the greedy output wins any tie.

Only hard guard failures remove a candidate: a soft rejection (repeat, ref) can still be right, and the loop lets the
model insist on it. The vote key is the exact text of a call (`action_key`). The logged confidence is
P(p_first > p_second) of the two leading actions under a uniform Beta prior (Adaptive-Consistency, Aggarwal et al.,
EMNLP 2023).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from ..llm.base import Candidate
from .actions import STOP, canonical_call, parse_action


@dataclass
class SelectConfig:
    filter_guard: bool = True


def majority_confidence(first: int, second: int) -> float:
    """P(p_first > p_second) for vote counts `first` and `second` under a uniform prior: the Beta(first+1, second+1)
    stopping rule of Adaptive-Consistency, which equals P(Binomial(first+second+1, 1/2) <= first)."""
    n = first + second + 1
    return sum(math.comb(n, k) for k in range(first + 1)) / 2 ** n


def action_key(text: str) -> str | None:
    action = parse_action(text)
    if action.kind == "invalid":
        return None
    if action.kind == STOP:
        return STOP
    return canonical_call(action.call)


def select(candidates: list[Candidate], guard=None, config: SelectConfig | None = None,
           key=action_key) -> tuple[Candidate, dict]:
    """Returns the chosen candidate and a short log of the vote. `key` maps a text to its vote key (None = invalid);
    the earliest candidate of the winning group is chosen."""
    config = config or SelectConfig()
    if len(candidates) == 1:
        return candidates[0], {}
    keys = [key(c.text) for c in candidates]
    valid = [i for i, k in enumerate(keys) if k is not None]
    pool, filtered = valid, 0
    if config.filter_guard and guard is not None and key is action_key:
        kept = []
        for i in valid:
            action = parse_action(candidates[i].text)
            if action.kind == "call":
                verdict = guard.peek(action.call)
                if not verdict.ok and not verdict.soft:
                    filtered += 1
                    continue
            kept.append(i)
        pool = kept or valid
    if not pool:
        return candidates[0], {"n": len(candidates), "valid": 0}
    members: dict[str, list[int]] = defaultdict(list)
    for i in pool:
        members[keys[i]].append(i)
    ranked = sorted(members, key=lambda k: (-len(members[k]), members[k][0]))
    best = len(members[ranked[0]])
    second = len(members[ranked[1]]) if len(ranked) > 1 else 0
    tied = [k for k, v in members.items() if len(v) == best]
    chosen = min(tied, key=lambda k: members[k][0])  # the key that appears first (greedy when it survived)
    index = members[chosen][0]
    info = {"n": len(candidates), "valid": len(valid), "filtered": filtered, "votes": best, "pool": len(pool),
            "distinct": len(members), "chosen": index, "confidence": round(majority_confidence(best, second), 4),
            "top": [members[k][0] for k in ranked[:4]]}  # one candidate per leading action, most votes first
    return candidates[index], info
