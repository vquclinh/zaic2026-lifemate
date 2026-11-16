import json

from conftest import needs_data

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.guard import Guard, GuardConfig
from lifemate.io.catalog import ASK_TOOL
from lifemate.llm.base import ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder


def _sample_with(split, predicate):
    return next(s for s in split.samples if predicate(s))


@needs_data
def test_hard_checks_never_block_gold(train):
    """Every gold call of train, replayed in order through the guard: no hard check fires."""
    split, catalog, zaic = train
    blocked = []
    for sample in split.samples:
        env = zaic.tool_env(sample["id"])
        guard = Guard(catalog, sample["context"].get("installed_apps") or {}, env.validate,
                      IdIndex.from_history(sample.get("history") or []), GuardConfig())
        for call in (sample.get("label") or {}).get("tool_calls") or []:
            verdict = guard.check(call)
            if not verdict.ok and not verdict.soft:
                blocked.append((sample["id"], verdict.check))
            elif not verdict.ok:  # the model would insist; the second try passes
                guard.check(call)
            guard.record(call, env.call(call["name"], call.get("arguments") or {}))
    assert not blocked, blocked[:5]


@needs_data
def test_guard_rejections(train):
    split, catalog, zaic = train
    s = _sample_with(split, lambda s: "sms" in s["context"]["installed_apps"])
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    assert guard.check({"name": "nope.tool", "arguments": {}}).check == "tool"
    assert guard.check({"name": "sms.send", "arguments": {"bogus": 1}}).check == "keys"
    assert guard.check({"name": ASK_TOOL, "arguments": {"tool_name": "sms.send", "params": ["x"]}}).check == "ask"
    two = catalog.param_names("sms.send")[:2]
    assert guard.check({"name": ASK_TOOL, "arguments": {"tool_name": "sms.send", "params": two}}).check == "ask"
    assert env.get_tool_calls() == []  # nothing reached the environment


@needs_data
def test_loop_feedback_insist_and_ask_stop(train):
    split, catalog, zaic = train
    s = _sample_with(split, lambda s: "sms" in s["context"]["installed_apps"] and not s.get("history"))
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    conv = PromptBuilder(catalog).build(s, {}, ["x"])
    ask = {"name": ASK_TOOL, "arguments": {"tool_name": "sms.send", "params": [catalog.param_names("sms.send")[0]]}}
    llm = ScriptedLLM(["garbage", '{"name": "sms.send", "arguments": {"bogus": 1}}', json.dumps(ask),
                       '{"name": "sms.send", "arguments": {}}'])
    trace = run_agent(conv, lambda m: llm.step(m, None), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig())
    assert trace.stop_reason == "ask"
    assert env.get_tool_calls() == [ask]  # the invalid and rejected outputs never reached the environment
    kinds = [st["kind"] for st in trace.steps]
    assert kinds == ["invalid", "call", "call"]
