"""Choosing one action among several decoded candidates (upgrade U1 of the architecture review).

Recipe, following the evidence collected in the review:
- sampling several outputs and taking the majority beats debate and self-reflection at equal compute
  (Li et al., TMLR 2024; Smit et al., ICML 2024);
- voting alone can hurt small models on hard items, so candidates are first filtered by an external check (our guard),
  and the greedy output wins any tie unless the tie-break is set to log-probability
  (self-certainty style confidence, Kang et al., NeurIPS 2025).

Only hard guard failures remove a candidate: a soft rejection (repeat, ref, ground) can still be right, and the loop
lets the model insist on it.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..llm.base import Candidate
from .actions import STOP, canonical_call, parse_action


@dataclass
class SelectConfig:
    filter_guard: bool = True
    tie_break: str = "greedy"  # greedy | logprob


def action_key(text: str) -> str | None:
    action = parse_action(text)
    if action.kind == "invalid":
        return None
    if action.kind == STOP:
        return STOP
    return canonical_call(action.call)


def select(candidates: list[Candidate], guard=None, config: SelectConfig | None = None,
           key=action_key) -> tuple[Candidate, dict]:
    """Returns the chosen candidate and a short log of the vote. `key` maps a text to its vote key (None = invalid)."""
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
    best = max(len(v) for v in members.values())
    tied = [k for k, v in members.items() if len(v) == best]
    if len(tied) > 1 and config.tie_break == "logprob":
        def confidence(k):
            return sum(candidates[i].logprob for i in members[k]) / len(members[k])
        chosen = max(tied, key=lambda k: (confidence(k), -members[k][0]))
    else:
        chosen = min(tied, key=lambda k: members[k][0])  # the key that appears first (greedy when it survived)
    index = members[chosen][0]
    info = {"n": len(candidates), "valid": len(valid), "filtered": filtered, "votes": best, "pool": len(pool),
            "distinct": len(members), "chosen": index}
    return candidates[index], info
