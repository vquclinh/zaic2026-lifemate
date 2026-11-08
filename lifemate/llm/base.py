"""The interface between the agent loop and a language model, plus scripted backends for tests.

A backend turns chat messages (and the action schema of the current step) into the raw text of one action.
Voting, grammar compilation and chat templating are the backend's business; the loop only sees text.

candidates(messages, schema, n, start, role) returns candidates start .. start+n-1 of a fixed, reproducible
sequence (candidate 0 is greedy), so adaptive voting can ask for more of them later. `role` picks the adapter of a
backend with LoRA roles (plan, executor, verifier); backends without adapters ignore it."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from ..agent.actions import canonical_call, parse_action


@dataclass
class Candidate:
    """One decoded output. `logprob` is the mean token log-probability (0.0 when the backend does not report it);
    the first candidate of a list is always the greedy one. `tokens` (the decoded tokens) and `top` (per token, the
    top alternatives as (text, log-probability)) are filled only when the caller asks for top log-probabilities
    (plan mode probabilities, agent/plan.py)."""
    text: str
    logprob: float = 0.0
    tokens: list[str] | None = None
    top: list[list[tuple[str, float]]] | None = None


class LLMBackend(Protocol):
    def step(self, messages: list[dict], schema: dict | None) -> str: ...

    def candidates(self, messages: list[dict], schema: dict | None, n: int, start: int = 0,
                   role: str = "executor", top_logprobs: int | None = None) -> list[Candidate]: ...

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

    def candidates(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                   role: str = "executor", top_logprobs: int | None = None) -> list[Candidate]:
        if start > 0:  # deterministic: more samples would all be the same action
            return []
        if schema is not None and "mode" in (schema.get("properties") or {}):
            return [Candidate(self.plan(schema["properties"]["mode"].get("enum")))]
        return [Candidate(self.step(messages, schema))]

    def plan(self, modes: list[str] | None = None) -> str:
        """The plan that the gold calls imply (plan step of the agent, see agent/plan.py); a schema that allows one
        mode only (a forced plan) gets that mode."""
        from ..agent.plan import plan_text
        from ..io.catalog import ASK_TOOL
        names = [c["name"] for c in self.calls]
        mode = "none" if not names else ("ask" if names[-1] == ASK_TOOL else "act")
        if modes and len(modes) == 1:
            mode = modes[0]
        return plan_text("", mode, names)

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

    def __init__(self, texts: list):
        super().__init__([])
        self.texts = list(texts)

    def candidates(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                   role: str = "executor", top_logprobs: int | None = None) -> list[Candidate]:
        """An entry of `texts` may be a list: the candidates of one step, greedy first. With start > 0 (adaptive
        voting asks for more), the next entry is read as the extra candidates of the same step."""
        if self.i >= len(self.texts):
            return [] if start > 0 else [Candidate(json.dumps({"name": "stop", "arguments": {}}))]
        entry = self.texts[self.i]
        self.i += 1
        return [Candidate(t) for t in entry] if isinstance(entry, list) else [Candidate(entry)]

    def step(self, messages: list[dict], schema: dict | None) -> str:
        return self.candidates(messages, schema, 1)[0].text
