"""Trajectories: the conversation of one sample exactly as the agent saw it, with the assistant messages to learn from.

A trajectory is what the agent loop builds at inference (prompt/builder.py, agent/loop.py): the system and user
messages, then the plan (when the plan step is on), the actions and the tool results, ending with the last action
(stop, or sys.ask_missing_info). Training data is made by running the real agent, so prompts, schemas rendering, tool
result annotation and guard feedback are byte for byte those of inference:

- gold replay (SFT): the gold calls are replayed through the agent by an oracle model, on the transcripts of the
  cross-fitted recogniser (eval/cache_asr.py) or on the reference transcripts, and the plan's request is the
  reference transcript of the final turn (generative error correction target);
- rollouts (RSFT, DPO, verifier): the model's own sampled trajectories, each scored with the competition metric.

Row format (JSONL):

    {"id", "source": "gold" | "rollout", "transcripts": "asr" | "reference", "messages": [...],
     "targets": [indices of assistant messages to learn], "score", "f1", "stop_reason", "plan": bool, ...}

An assistant message is not a target when the guard or the parser turned it down (the next message is a
"not_executed" feedback): the model should not learn to repeat it.
"""
from __future__ import annotations

import json

from ..agent.actions import STOP, parse_action
from ..agent.plan import parse_plan, plan_text
from ..io.catalog import ASK_TOOL
from ..llm.base import OracleLLM
from ..prompt.builder import action_text

COMPLETE = {"stop", "ask", "plan_none"}


class GoldLLM(OracleLLM):
    """The oracle of llm/base.py, with the reference transcript as the plan's rewritten request."""

    def __init__(self, calls: list[dict], request: str = "", count_tokens=None):
        super().__init__(calls)
        self.request = request
        self.counter = count_tokens  # the serving tokenizer's count, so prompt trimming is that of inference

    def count_tokens(self, messages: list[dict]) -> int:
        return self.counter(messages) if self.counter else super().count_tokens(messages)

    def plan(self, modes: list[str] | None = None) -> str:
        plan = json.loads(super().plan(modes))
        return plan_text(self.request, plan["mode"], plan["calls"])


def rejected(message: dict | None) -> bool:
    return message is not None and '"not_executed": true' in (message.get("content") or "")


def targets(messages: list[dict]) -> list[int]:
    """Indices of the assistant messages after the head that were accepted (not followed by feedback)."""
    first = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
    out = []
    for i in range(first, len(messages)):
        if messages[i].get("role") != "assistant":
            continue
        if rejected(messages[i + 1] if i + 1 < len(messages) else None):
            continue
        text = messages[i].get("content") or ""
        if parse_action(text).kind == "invalid" and (i != first or parse_plan(text) is None):
            continue
        out.append(i)
    return out


def final_messages(record: dict) -> list[dict] | None:
    """The trajectory of an agent record (Agent.keep_messages): the conversation up to and including the last
    action. The loop does not add the stop action to the conversation, so it is appended here; after
    sys.ask_missing_info the trailing tool result is dropped."""
    messages = list(record.get("messages") or [])
    trace = record.get("trace") or {}
    if not messages:
        return None
    reason = trace.get("stop_reason")
    steps = trace.get("steps") or []
    if reason == "stop":
        last = steps[-1] if steps else {}
        thought = parse_action(last.get("raw") or "").thought
        messages.append({"role": "assistant", "content": action_text(STOP, {}, thought)})
    while messages and messages[-1].get("role") != "assistant":
        messages.pop()
    return messages if len(messages) > 2 else None


def trajectory(sample: dict, record: dict, score, source: str, transcripts: str, plan: bool, **extra) -> dict | None:
    messages = final_messages(record)
    if messages is None:
        return None
    reason = (record.get("trace") or {}).get("stop_reason", "")
    calls = record.get("line", {}).get("tool_calls") or []
    return {"id": sample["id"], "source": source, "transcripts": transcripts, "messages": messages,
            "targets": targets(messages), "score": score.score, "f1": score.f1, "hash_ok": score.hash_ok,
            "stop_reason": reason, "complete": reason in COMPLETE, "plan": plan,
            "asked": bool(calls) and calls[-1].get("name") == ASK_TOOL, "calls": calls, **extra}


def gold_trajectory(agent, scorer, sample: dict, transcripts, source_name: str, count_tokens=None) \
        -> tuple[dict | None, dict]:
    """Replays the gold calls of `sample` through `agent` (a runtime.pipeline.Agent) and returns the trajectory, or
    None when the replay does not reach the gold state, plus the agent record."""
    label = sample.get("label") or {}
    agent.llm = GoldLLM(label.get("tool_calls") or [], sample.get("audio_text") or "", count_tokens)
    agent.keep_messages = True
    line, record = agent.answer(sample, transcripts)
    score = scorer.score(sample, line["tool_calls"], line["state_hash"])
    if score.score < 1.0 or "error" in record:
        return None, record
    return trajectory(sample, record, score, "gold", source_name, agent.config.plan.enabled), record
