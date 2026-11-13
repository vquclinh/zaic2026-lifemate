"""Choosing one action among several decoded candidates (upgrade U1 of the architecture review).

Recipe, following the evidence collected in the review:
- sampling several outputs and taking the majority beats debate and self-reflection at equal compute
  (Li et al., TMLR 2024; Smit et al., ICML 2024);
- voting alone can hurt small models on hard items, so candidates are first filtered by an external check (our guard),
  and the greedy output wins any tie unless the tie-break is set to log-probability
  (self-certainty style confidence, Kang et al., NeurIPS 2025).

Only hard guard failures remove a candidate: a soft rejection (repeat, ref, ground) can still be right, and the loop
lets the model insist on it.

Adaptive voting (round-2 review; Adaptive-Consistency, Aggarwal et al., EMNLP 2023): candidates are drawn in rounds
and drawing stops once the leading action is confidently the majority, P(p_first > p_second) under a uniform Beta
prior. On math the paper cut samples 3.3 times (40 to 13.8) for a 0.1 point loss at threshold 0.95. With threshold
0.9, three agreeing candidates stop at once (0.9375), and a split vote draws more, up to the maximum.

Vote key (round 29). `action_key` is the exact text of a call, so two candidates that call the same tool with the
same IDs but word a message differently split their votes: with "send A", "send B", "send C", "stop", "stop" the stop
wins although three of five want to send. A third of the requests have such a call (free-text arguments, the ones
the scorer matches by token-F1). `match_key(catalog)` votes on the tool and its exactly-scored arguments only, and
`text_medoid(catalog)` then takes, inside the winning group, the wording closest to the others (token-F1, the
scorer's own measure; the earliest candidate on a tie, so greedy when it is in the group).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from ..llm.base import Candidate
from ..scoring.matching import token_f1
from .actions import STOP, canonical_call, parse_action


@dataclass
class SelectConfig:
    filter_guard: bool = True
    tie_break: str = "greedy"  # greedy | logprob


@dataclass
class AdaptiveConfig:
    first: int = 3  # candidates of the first round (greedy first)
    step: int = 2  # candidates added per further round
    max: int = 8  # never more candidates than this
    confidence: float = 0.9  # stop once the leading action is the majority with this probability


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


TEXT = "\u0000text"  # stands for a free-text argument in a match key


def _fuzzy_texts(catalog, call: dict) -> dict[str, str]:
    name = call.get("name")
    fuzzy = catalog.fuzzy_params(name) if name in catalog.tools else set()
    return {k: v for k, v in (call.get("arguments") or {}).items() if k in fuzzy and isinstance(v, str) and v}


def match_key(catalog):
    """A vote key under which free-text arguments do not split the vote: the tool, its exactly-scored arguments, and
    which free-text arguments are filled."""
    def key(text: str) -> str | None:
        action = parse_action(text)
        if action.kind == "invalid":
            return None
        if action.kind == STOP:
            return STOP
        texts = _fuzzy_texts(catalog, action.call)
        args = {k: (TEXT if k in texts else v) for k, v in (action.call.get("arguments") or {}).items()}
        return canonical_call({"name": action.call.get("name"), "arguments": args})
    key.actions = True  # votes on actions: the guard filter applies
    return key


def text_medoid(catalog):
    """`pick(candidates, indices)` for `select`: among candidates with the same match key, the one whose free-text
    arguments are closest (mean token-F1) to those of the others; the earliest on a tie."""
    def pick(candidates: list[Candidate], indices: list[int]) -> int:
        if len(indices) < 3:
            return indices[0]  # one wording, or two that cannot outvote each other: the earliest
        texts = [_fuzzy_texts(catalog, parse_action(candidates[i].text).call or {}) for i in indices]
        if not any(texts):
            return indices[0]

        def closeness(a: int) -> float:
            total = 0.0
            for b in range(len(indices)):
                if b != a:
                    keys = set(texts[a]) | set(texts[b])
                    total += sum(token_f1(texts[a].get(k, ""), texts[b].get(k, "")) for k in keys) / max(1, len(keys))
            return total
        scores = [closeness(a) for a in range(len(indices))]
        return indices[max(range(len(indices)), key=lambda a: (round(scores[a], 9), -a))]
    return pick


def select(candidates: list[Candidate], guard=None, config: SelectConfig | None = None,
           key=action_key, pick=None) -> tuple[Candidate, dict]:
    """Returns the chosen candidate and a short log of the vote. `key` maps a text to its vote key (None = invalid);
    `pick(candidates, indices)` chooses inside the winning group (default: its earliest candidate)."""
    config = config or SelectConfig()
    if len(candidates) == 1:
        return candidates[0], {}
    keys = [key(c.text) for c in candidates]
    valid = [i for i, k in enumerate(keys) if k is not None]
    pool, filtered = valid, 0
    if config.filter_guard and guard is not None and (key is action_key or getattr(key, "actions", False)):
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
    if len(tied) > 1 and config.tie_break == "logprob":
        def confidence(k):
            return sum(candidates[i].logprob for i in members[k]) / len(members[k])
        chosen = max(tied, key=lambda k: (confidence(k), -members[k][0]))
    else:
        chosen = min(tied, key=lambda k: members[k][0])  # the key that appears first (greedy when it survived)
    index = members[chosen][0] if pick is None else pick(candidates, members[chosen])
    info = {"n": len(candidates), "valid": len(valid), "filtered": filtered, "votes": best, "pool": len(pool),
            "distinct": len(members), "chosen": index, "confidence": round(majority_confidence(best, second), 4),
            "top": [members[k][0] for k in ranked[:4]]}  # one candidate per leading action, most votes first
    return candidates[index], info


def adaptive_select(draw, guard=None, config: SelectConfig | None = None, adaptive: AdaptiveConfig | None = None,
                    key=action_key, deadline=None, pick=None) -> tuple[list[Candidate], Candidate, dict]:
    """`draw(n, start)` decodes candidates start .. start+n-1 (candidate 0 is greedy). Returns all candidates drawn,
    the chosen one and the vote log of the last round."""
    adaptive = adaptive or AdaptiveConfig()
    candidates = list(draw(min(adaptive.first, adaptive.max), 0)) or [Candidate("")]
    rounds = 1
    while True:
        chosen, info = select(candidates, guard, config, key, pick)
        confidence = info.get("confidence", 1.0 if len(candidates) == 1 else 0.0)
        if confidence >= adaptive.confidence or len(candidates) >= adaptive.max or \
                (deadline is not None and deadline.expired()):
            break
        more = list(draw(min(adaptive.step, adaptive.max - len(candidates)), len(candidates)))
        if not more:
            break
        candidates.extend(more)
        rounds += 1
    info = dict(info, rounds=rounds)
    return candidates, chosen, info
