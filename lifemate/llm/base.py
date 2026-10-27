"""The interface between the agent loop and a language model, plus scripted backends for tests.

A backend turns chat messages (and the action schema of the current step) into the raw text of one action.
Voting, grammar compilation and chat templating are the backend's business; the loop only sees text."""
from __future__ import annotations

import json
from collections import Counter
from typing import Protocol

from ..agent.actions import canonical_call, parse_action


class LLMBackend(Protocol):
    def step(self, messages: list[dict], schema: dict | None) -> str: ...

    def count_tokens(self, messages: list[dict]) -> int: ...


def vote(texts: list[str]) -> str:
    """Majority over the parsed actions of several samples. Ties go to the earliest text, so putting the greedy
    sample first makes voting fall back to greedy decoding when there is no majority."""
    keys = []
    for text in texts:
        action = parse_action(text)
        keys.append("invalid" if action.kind == "invalid" else
                    canonical_call({"name": action.name, "arguments": action.arguments}))
    counts = Counter(k for k in keys if k != "invalid")
    if not counts:
        return texts[0]
    best = max(counts.values())
    for text, key in zip(texts, keys):
        if counts.get(key) == best:
            return text
    return texts[0]


class OracleLLM:
    """Replays a fixed list of calls, then stops. With a sample's gold calls it gives the upper bound of the loop,
    guard and scorer plumbing (tests and calibration). When the guard turns a call down, the oracle sends the same
    call again (it "insists"), which is what lets a correct call through a soft check."""

    def __init__(self, calls: list[dict]):
        self.calls = list(calls)
        self.i = 0

    def step(self, messages: list[dict], schema: dict | None) -> str:
        if self.i > 0 and messages and '"not_executed": true' in (messages[-1].get("content") or ""):
            self.i -= 1
        if self.i >= len(self.calls):
            return json.dumps({"name": "stop", "arguments": {}})
        call = self.calls[self.i]
        self.i += 1
        return json.dumps({"name": call["name"], "arguments": call.get("arguments") or {}}, ensure_ascii=False)

    def count_tokens(self, messages: list[dict]) -> int:
        return sum(len(m.get("content") or "") for m in messages) // 3


class ScriptedLLM(OracleLLM):
    """Returns the given raw texts one by one (tests of invalid outputs and guard feedback)."""

    def __init__(self, texts: list[str]):
        super().__init__([])
        self.texts = list(texts)

    def step(self, messages: list[dict], schema: dict | None) -> str:
        if self.i >= len(self.texts):
            return json.dumps({"name": "stop", "arguments": {}})
        text = self.texts[self.i]
        self.i += 1
        return text
