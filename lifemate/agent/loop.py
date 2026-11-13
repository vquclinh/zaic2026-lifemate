"""The agent loop of one sample: decode one action, check it, run it, feed the result back, until stop.

The loop knows nothing about the model or the speech recogniser. `decode(messages)` returns the raw text of the next
action, or a list of candidates (greedy first) from which agent/select.py picks one; the backend applies the grammar.
`plan(messages)`, when given, returns the candidates of the plan step (agent/plan.py), decoded once before the first
action. `env` is the sample's single ToolEnv session.

`rules`, when given, is asked about every proposed call before the guard (agent/rules.py, round 12): it can correct
the arguments, run a read first, replace the call, or block it with a not-executed message.

`item_check`, when given, is asked about every call that reaches the guard (agent/layers.py ItemCheck, round 13):
for a write whose ID was picked from a listing, the model answers which listed item the request means, and the call
uses that answer.

`plan_ask(messages)`, when given with `plan_ask_threshold`, decodes the plan again with the mode fixed to "ask"; it is
used when the first plan did not ask but gave P(ask) >= the threshold (agent/plan.py, ask threshold).

Round-2 additions, each off by default: adaptive voting (`decode(messages, n, start)` is then called in rounds, see
agent/select.py), a verifier for split votes (`verify`, agent/verifier.py), and name snapping of the chosen call
(`guard.snapper`, guard/snapping.py).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..guard.checks import Guard, annotate_result
from ..io.catalog import ASK_TOOL, Catalog
from ..llm.base import Candidate
from ..prompt.builder import Conversation, action_text
from .actions import STOP, parse_action
from .internal_tools import run_internal
from .plan import choose_plan, mode_probs, plan_text
from .rules import Rules
from .select import AdaptiveConfig, SelectConfig, action_key, adaptive_select, match_key, select, text_medoid
from .verifier import Verify, rerank


@dataclass
class AgentConfig:
    max_steps: int = 16  # decoded actions of any kind, stop included
    max_invalid: int = 2  # unparsable outputs tolerated before the turn is ended
    max_internal: int = 4  # local.calc / local.time calls
    max_rejected: int = 3  # guard rejections tolerated before the turn is ended
    stop_after_ask: bool = True  # sys.ask_missing_info is always the last call
    filter_candidates: bool = True  # drop candidates that fail a hard guard check before voting
    tie_break: str = "greedy"  # greedy | logprob, between equally voted candidates
    vote_key: str = "exact"  # exact: the whole call | match: free-text arguments do not split the vote (select.py)
    plan_stop_on_none: bool = False  # a plan with mode "none" ends the sample without any call
    plan_ask_threshold: float | None = None  # ask when P(ask) of the greedy plan reaches this (needs plan_ask)
    adaptive: AdaptiveConfig | None = None  # None: decode(messages) once per step; else draw in rounds
    verify_below: float = 0.9  # call the verifier when the vote confidence is below this
    verify_top: int = 3  # leading actions shown to the verifier
    # Round 11, plan tracker: when the model stops while a write tool of its own "act" plan was never called, it is
    # reminded once (a not-executed tool message) and decides again; a second stop ends the turn as before.
    plan_tracker: bool = False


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


def _shown(text: str) -> str:
    action = parse_action(text)
    return action_text(action.name, action.arguments, action.thought) if action.kind != "invalid" else text


def undone_writes(trace: AgentTrace, catalog: Catalog) -> list[str]:
    """Write tools of the chosen "act" plan that were not executed yet, one entry per missing call."""
    plan = (trace.plan or {}).get("plan") or {}
    if plan.get("mode") != "act":
        return []
    planned = Counter(n for n in plan.get("calls") or [] if n != ASK_TOOL and catalog.kind(n) == "write")
    left = planned - Counter(c.get("name") for c in trace.calls)
    out = []
    for name in plan.get("calls") or []:  # in plan order
        if left[name] > 0:
            out.append(name)
            left[name] -= 1
    return out


def plan_reminder(undone: list[str]) -> str:
    names = ", ".join(dict.fromkeys(undone))
    return (f"stop not executed: your plan includes {names}, which has not been called yet. Call it now if the "
            "request still needs it; if it is not needed after what you have read, answer stop again.")


def run_agent(conv: Conversation, decode: Callable[..., Decoded], env, guard: Guard, catalog: Catalog,
              now: str, config: AgentConfig | None = None, deadline=None,
              plan: Callable[[list[dict]], Decoded] | None = None, verify: Verify | None = None,
              plan_ask: Callable[[list[dict]], Decoded] | None = None, rules: Rules | None = None,
              item_check=None) -> AgentTrace:
    config = config or AgentConfig()
    trace = AgentTrace()
    start = time.monotonic()
    n_invalid = n_internal = n_rejected = 0
    reminded = False
    select_config = SelectConfig(filter_guard=config.filter_candidates, tie_break=config.tie_break)
    if config.vote_key not in ("exact", "match"):
        raise ValueError(f"agent.vote_key must be exact or match, not {config.vote_key!r}")
    vote_key = match_key(catalog) if config.vote_key == "match" else action_key
    vote_pick = text_medoid(catalog) if config.vote_key == "match" else None

    if plan is not None and not (deadline is not None and deadline.expired()):
        plan_candidates = _as_candidates(plan(conv.messages()))
        chosen, raw, info = choose_plan(plan_candidates, config.tie_break)
        trace.plan = {"plan": chosen, "raw": raw, **({"vote": info} if info else {})}
        probs = mode_probs(plan_candidates[0])
        if probs is not None:
            trace.plan["mode_probs"] = {k: round(v, 5) for k, v in probs.items()}
        t = config.plan_ask_threshold
        if t is not None and plan_ask is not None and chosen is not None and chosen["mode"] != "ask" \
                and probs is not None and probs["ask"] >= t and not (deadline is not None and deadline.expired()):
            forced, forced_raw, _ = choose_plan(_as_candidates(plan_ask(conv.messages())), config.tie_break)
            if forced is not None:
                trace.plan["switched"] = {"from": chosen, "raw": raw}
                chosen, raw = forced, forced_raw
                trace.plan["plan"], trace.plan["raw"] = chosen, raw
        if chosen is not None:
            conv.add_action(plan_text(chosen["request"], chosen["mode"], chosen["calls"]))
            if config.plan_stop_on_none and chosen["mode"] == "none":
                trace.stop_reason = "plan_none"
                trace.seconds = time.monotonic() - start
                return trace

    for step in range(config.max_steps):
        if deadline is not None and deadline.expired():
            trace.stop_reason = "deadline"
            break
        messages = conv.messages()
        if config.adaptive is not None:
            candidates, candidate, vote_info = adaptive_select(
                lambda n, start: _as_candidates(decode(messages, n, start)), guard, select_config, config.adaptive,
                key=vote_key, deadline=deadline, pick=vote_pick)
        else:
            candidates = _as_candidates(decode(messages))
            candidate, vote_info = select(candidates, guard, select_config, vote_key, vote_pick)
        if verify is not None and vote_info.get("distinct", 1) > 1 and \
                vote_info.get("confidence", 1.0) < config.verify_below:
            index, scores = rerank(messages, candidates, vote_info, verify, config.verify_top, _shown)
            candidate = candidates[index]
            vote_info = dict(vote_info, verifier=scores, chosen=index)
        raw = candidate.text
        action = parse_action(raw)
        record = {"step": step, "raw": raw, "kind": action.kind, "name": action.name,
                  "arguments": action.arguments}
        if vote_info:
            record["vote"] = vote_info
        trace.steps.append(record)
        if action.kind == "call" and guard.snapper is not None:
            snapped, changed = guard.snapper.snap_call(catalog, action.call)
            if changed:
                action.arguments = snapped["arguments"]
                record["arguments"] = action.arguments
                record["snapped"] = {k: list(v) for k, v in changed.items()}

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
                    conv.add_action(action_text(STOP, {}, action.thought))
                    conv.add_feedback(stop_act.feedback)
                    continue
            undone = undone_writes(trace, catalog) if config.plan_tracker and not reminded else []
            if undone:
                reminded = True
                record["reminder"] = undone
                conv.add_action(action_text(STOP, {}, action.thought))
                conv.add_feedback(plan_reminder(undone))
                continue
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
                conv.replace_last_action(action_text(call["name"], call["arguments"], action.thought))
        if item_check is not None and not (deadline is not None and deadline.expired()):
            checked = item_check.check(conv.messages(), call)  # round 13 (agent/layers.py)
            if checked is not None:
                call, note = checked
                record["item_check"] = note
                if note["changed"]:
                    record["item_check"]["call"] = call
                    conv.replace_last_action(action_text(call["name"], call["arguments"], action.thought))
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
