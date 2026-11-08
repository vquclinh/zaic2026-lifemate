"""Verifier for split votes (round-2 review, execution stream; upgrade U3 of the first review).

When the candidates of a step disagree, each leading action is shown to a verifier after the conversation, followed
by a yes/no question; the score is P(yes) from the next-token distribution (GenRM, ICLR 2025: a verifier answering
"yes" or "no" as next-token prediction; ToolRM, arXiv 2509.11963: outcome reward models for tool calls). The action
with the highest score wins. The same conversation prefix as the executor keeps the prefix cache warm.

In Phase 3 the verifier is a LoRA trained on scored rollouts (no-call candidates included); before that the base model
can play the role zero-shot, as an ablation.
"""
from __future__ import annotations

from typing import Callable

from ..llm.base import Candidate

QUESTION = ("Check the last assistant action above. Is it the correct next step for the user's final request: the "
            "right tool (or stop, or asking for a missing value), with every argument taken from the request, the "
            "history or a tool result? Answer yes or no.")

Verify = Callable[[list[list[dict]]], list[float]]


def verifier_messages(messages: list[dict], action: str) -> list[dict]:
    return list(messages) + [{"role": "assistant", "content": action}, {"role": "user", "content": QUESTION}]


def rerank(messages: list[dict], candidates: list[Candidate], info: dict, verify: Verify, top: int = 3,
           render=lambda text: text) -> tuple[int, dict]:
    """Index of the candidate to keep among the leading ones of a vote (`info["top"]`), and the scores for the log.
    `render(text)` gives the assistant text of a candidate as the conversation would show it."""
    leading = list(info.get("top") or [])[:top]
    if len(leading) < 2:
        return info.get("chosen", 0), {}
    scores = verify([verifier_messages(messages, render(candidates[i].text)) for i in leading])
    best = max(range(len(leading)), key=lambda j: (scores[j], -j))
    return leading[best], {str(i): round(s, 4) for i, s in zip(leading, scores)}
