"""The agent loop of one sample: decode one action, check it, run it, feed the result back, until stop.

The loop knows nothing about the model or the speech recogniser. `decode(messages)` returns the raw text of the next
action (the LLM backend applies the grammar and any voting), `env` is the sample's single ToolEnv session.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from ..guard.checks import Guard, annotate_result
from ..io.catalog import ASK_TOOL, Catalog
from ..prompt.builder import Conversation, action_text
from .actions import STOP, parse_action
from .internal_tools import run_internal


@dataclass
class AgentConfig:
    max_steps: int = 16  # decoded actions of any kind, stop included
    max_invalid: int = 2  # unparsable outputs tolerated before the turn is ended
    max_internal: int = 4  # local.calc / local.time calls
    max_rejected: int = 3  # guard rejections tolerated before the turn is ended
    stop_after_ask: bool = True  # sys.ask_missing_info is always the last call


@dataclass
class AgentTrace:
    steps: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)  # calls sent to env.call, in order
    stop_reason: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {"steps": self.steps, "calls": self.calls, "stop_reason": self.stop_reason,
                "seconds": round(self.seconds, 3)}


def run_agent(conv: Conversation, decode: Callable[[list[dict]], str], env, guard: Guard, catalog: Catalog,
              now: str, config: AgentConfig | None = None, deadline=None) -> AgentTrace:
    config = config or AgentConfig()
    trace = AgentTrace()
    start = time.monotonic()
    n_invalid = n_internal = n_rejected = 0

    for step in range(config.max_steps):
        if deadline is not None and deadline.expired():
            trace.stop_reason = "deadline"
            break
        raw = decode(conv.messages())
        action = parse_action(raw)
        record = {"step": step, "raw": raw, "kind": action.kind, "name": action.name,
                  "arguments": action.arguments}
        trace.steps.append(record)

        if action.kind == "invalid":
            n_invalid += 1
            record["feedback"] = action.error
            if n_invalid > config.max_invalid:
                trace.stop_reason = "invalid_output"
                break
            conv.add_action((raw or "").strip()[:400])
            conv.add_feedback(f"invalid action ({action.error}); answer with one JSON action")
            continue

        if action.kind == STOP:
            trace.stop_reason = "stop"
            break

        conv.add_action(action_text(action.name, action.arguments, action.thought))

        if action.kind == "internal":
            n_internal += 1
            if n_internal > config.max_internal:
                result = {"ok": False, "error": "helper limit reached; continue without helpers"}
            else:
                result = run_internal(action.name, action.arguments, now)
            record["result"] = result
            conv.add_result(result)
            continue

        call = action.call
        verdict = guard.check(call)
        if not verdict.ok:
            n_rejected += 1
            record["rejected"] = {"check": verdict.check, "error": verdict.error, "soft": verdict.soft}
            if verdict.check == "budget" or n_rejected > config.max_rejected:
                trace.stop_reason = "guard_" + verdict.check if verdict.check == "budget" else "too_many_rejections"
                break
            conv.add_feedback(verdict.error)
            continue

        result = env.call(action.name, action.arguments)
        guard.record(call, result)
        trace.calls.append(call)
        record["result"] = result
        conv.add_result(annotate_result(catalog, action.name, result))
        if config.stop_after_ask and action.name == ASK_TOOL:
            trace.stop_reason = "ask"
            break
    else:
        trace.stop_reason = "max_steps"

    trace.seconds = time.monotonic() - start
    return trace
