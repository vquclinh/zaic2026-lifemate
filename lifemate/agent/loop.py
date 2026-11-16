"""The agent loop of one sample: decode one action, check it, run it, feed the result back, until stop.

The loop knows nothing about the model or the speech recogniser. `decode(messages)` returns the raw text of the next
action, or a list of candidates (greedy first) from which agent/select.py picks one; the backend applies the grammar.
`plan(messages)`, when given, returns the candidates of the plan step (agent/plan.py), decoded once before the first
action. `env` is the sample's single ToolEnv session.

`rules`, when given, is asked about every proposed call before the guard (agent/rules.py): it can correct the
arguments, run a read first, replace the call, or block it with a not-executed message.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from ..guard.checks import Guard, annotate_result
from ..io.catalog import ASK_TOOL, Catalog
from ..llm.base import Candidate
from ..prompt.builder import Conversation, action_text
from .actions import STOP, parse_action
from .internal_tools import run_internal
from .plan import choose_plan, plan_text
from .rules import Rules
from .select import SelectConfig, select


@dataclass
class AgentConfig:
    max_steps: int = 16  # decoded actions of any kind, stop included
    max_invalid: int = 2  # unparsable outputs tolerated before the turn is ended
    max_internal: int = 4  # local.calc / local.time calls
    max_rejected: int = 3  # guard rejections tolerated before the turn is ended
    stop_after_ask: bool = True  # sys.ask_missing_info is always the last call
    filter_candidates: bool = True  # drop candidates that fail a hard guard check before voting


@dataclass
class AgentTrace:
    steps: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)  # calls sent to env.call, in order
    plan: dict | None = None
    stop_reason: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict:
        out = {"steps": self.steps, "calls": self.calls, "stop_reason": self.stop_reason,
               "seconds": round(self.seconds, 3)}
        if self.plan is not None:
            out["plan"] = self.plan
        return out


Decoded = str | list[Candidate]


def _as_candidates(out: Decoded) -> list[Candidate]:
    return [Candidate(out)] if isinstance(out, str) else list(out) or [Candidate("")]


def run_agent(conv: Conversation, decode: Callable[..., Decoded], env, guard: Guard, catalog: Catalog,
              now: str, config: AgentConfig | None = None, deadline=None,
              plan: Callable[[list[dict]], Decoded] | None = None, rules: Rules | None = None) -> AgentTrace:
    config = config or AgentConfig()
    trace = AgentTrace()
    start = time.monotonic()
    n_invalid = n_internal = n_rejected = 0
    select_config = SelectConfig(filter_guard=config.filter_candidates)

    if plan is not None and not (deadline is not None and deadline.expired()):
        chosen, raw, info = choose_plan(_as_candidates(plan(conv.messages())))
        trace.plan = {"plan": chosen, "raw": raw, **({"vote": info} if info else {})}
        if chosen is not None:
            conv.add_action(plan_text(chosen["request"], chosen["mode"], chosen["calls"]))

    for step in range(config.max_steps):
        if deadline is not None and deadline.expired():
            trace.stop_reason = "deadline"
            break
        candidate, vote_info = select(_as_candidates(decode(conv.messages())), guard, select_config)
        raw = candidate.text
        action = parse_action(raw)
        record = {"step": step, "raw": raw, "kind": action.kind, "name": action.name,
                  "arguments": action.arguments}
        if vote_info:
            record["vote"] = vote_info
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
            stop_act = rules.at_stop() if rules is not None else None
            if stop_act is not None:  # round 19: stop_retry (a read run again) or order_checkout (one reminder)
                record["rule"] = {"rule": stop_act.rule, "kind": "stop", **stop_act.note}
                if stop_act.kind == "insert" and guard.check(stop_act.call).ok:
                    extra = stop_act.call
                    extra_result = env.call(extra["name"], extra["arguments"])
                    guard.record(extra, extra_result)
                    rules.record(extra, extra_result)
                    trace.calls.append(extra)
                    trace.steps.append({"step": step, "kind": "call", "name": extra["name"],
                                        "arguments": extra["arguments"],
                                        "rule": {"rule": stop_act.rule, "kind": "stop", **stop_act.note},
                                        "result": extra_result})
                    conv.add_action(action_text(extra["name"], extra["arguments"]))
                    conv.add_result(annotate_result(catalog, extra["name"], extra_result))
                    if config.stop_after_ask and extra["name"] == ASK_TOOL:  # round 24, ask_later: the ask ends the turn
                        trace.stop_reason = "ask"
                        break
                    continue
                if stop_act.kind == "block":
                    conv.add_action(action_text(STOP, {}))
                    conv.add_feedback(stop_act.feedback)
                    continue
            trace.stop_reason = "stop"
            break

        conv.add_action(action_text(action.name, action.arguments))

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
        if rules is not None:  # round 12: hard-coded rule families (agent/rules.py)
            ruled = rules.before(call)
            if ruled is not None:
                record["rule"] = {"rule": ruled.rule, "kind": ruled.kind, **ruled.note}
                if ruled.kind == "block":
                    n_rejected += 1
                    if n_rejected > config.max_rejected:
                        trace.stop_reason = "too_many_rejections"
                        break
                    conv.add_feedback(ruled.feedback)
                    continue
                # run / insert / replace: the conversation shows the call that is actually made
                call = ruled.call
                record["rule"]["call"] = call
                conv.replace_last_action(action_text(call["name"], call["arguments"]))
        verdict = guard.check(call)
        if not verdict.ok:
            n_rejected += 1
            record["rejected"] = {"check": verdict.check, "error": verdict.error, "soft": verdict.soft}
            if verdict.check == "budget" or n_rejected > config.max_rejected:
                trace.stop_reason = "guard_" + verdict.check if verdict.check == "budget" else "too_many_rejections"
                break
            conv.add_feedback(verdict.error)
            continue

        result = env.call(call["name"], call["arguments"])
        guard.record(call, result)
        if rules is not None:
            rules.record(call, result)
        trace.calls.append(call)
        record["result"] = result
        conv.add_result(annotate_result(catalog, call["name"], result))
        follow = rules.after(call, result) if rules is not None else None
        if follow is not None and guard.check(follow.call).ok:  # round 14, empty_relax: the read runs right away
            extra = follow.call
            extra_result = env.call(extra["name"], extra["arguments"])
            guard.record(extra, extra_result)
            rules.record(extra, extra_result)
            trace.calls.append(extra)
            trace.steps.append({"step": step, "kind": "call", "name": extra["name"], "arguments": extra["arguments"],
                                "rule": {"rule": follow.rule, "kind": "after", **follow.note}, "result": extra_result})
            conv.add_action(action_text(extra["name"], extra["arguments"]))
            conv.add_result(annotate_result(catalog, extra["name"], extra_result))
        if config.stop_after_ask and call["name"] == ASK_TOOL:
            trace.stop_reason = "ask"
            break
    else:
        trace.stop_reason = "max_steps"

    trace.seconds = time.monotonic() - start
    return trace
