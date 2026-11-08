"""Round 11, training-free layers: the plan tracker (agent/loop.py)."""
import json

from conftest import needs_data

from lifemate.agent.loop import AgentConfig, AgentTrace, plan_reminder, run_agent, undone_writes
from lifemate.agent.plan import plan_text
from lifemate.guard import Guard, GuardConfig
from lifemate.io.catalog import Catalog
from lifemate.llm.base import ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder

CATALOG = Catalog({"apps": [{"id": "x", "tools": [
    {"name": "x.list", "kind": "read", "parameters": {"type": "object", "properties": {}}},
    {"name": "x.add", "kind": "write", "parameters": {"type": "object", "properties": {}}},
    {"name": "sys.ask_missing_info", "kind": "meta", "parameters": {"type": "object", "properties": {}}}]}]})


def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def test_undone_writes_counts_calls_and_ignores_reads():
    trace = AgentTrace(plan={"plan": {"request": "r", "mode": "act", "calls": ["x.list", "x.add", "x.add"]}})
    assert undone_writes(trace, CATALOG) == ["x.add", "x.add"]  # the read is not tracked
    trace.calls.append({"name": "x.add", "arguments": {}})
    assert undone_writes(trace, CATALOG) == ["x.add"]
    trace.calls.append({"name": "x.add", "arguments": {}})
    assert undone_writes(trace, CATALOG) == []
    for mode in ("ask", "none"):
        assert undone_writes(AgentTrace(plan={"plan": {"request": "r", "mode": mode, "calls": ["x.add"]}}),
                             CATALOG) == []
    assert undone_writes(AgentTrace(), CATALOG) == []  # no plan step
    assert "x.add" in plan_reminder(["x.add", "x.add"]) and plan_reminder(["x.add", "x.add"]).count("x.add") == 1


def _sample_with(split, app):
    return next(s for s in split.samples if app in s["context"]["installed_apps"] and not s.get("history"))


def _run(train, script, tracker):
    split, catalog, zaic = train
    s = _sample_with(split, "alarm")
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    conv = PromptBuilder(catalog).build(s, {}, ["x"])
    plan_llm = ScriptedLLM([plan_text("đặt báo thức", "act", ["alarm.create"])])
    llm = ScriptedLLM(script)
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(plan_tracker=tracker), plan=lambda m: plan_llm.candidates(m, None, 1))
    return trace, conv, env


@needs_data
def test_plan_tracker_reminds_once(train):
    _, catalog, _ = train
    assert catalog.kind("alarm.create") == "write"
    stop = _call("stop")
    # off: the first stop ends the turn
    trace, _, _ = _run(train, [stop], tracker=False)
    assert trace.stop_reason == "stop" and len(trace.steps) == 1 and "reminder" not in trace.steps[0]
    # on: the first stop is answered with a reminder, the model decides again; a second stop ends the turn
    trace, conv, env = _run(train, [stop, stop], tracker=True)
    assert trace.steps[0]["reminder"] == ["alarm.create"] and "reminder" not in trace.steps[1]
    assert trace.stop_reason == "stop" and env.get_tool_calls() == []
    feedback = [m for m in conv.messages() if "stop not executed" in str(m.get("content"))]
    assert len(feedback) == 1
    # on, and the model calls the planned tool after the reminder
    create = _call("alarm.create", time="2030-01-01T07:00:00+07:00")
    trace, _, env = _run(train, [stop, create, stop], tracker=True)
    assert [c["name"] for c in trace.calls] == ["alarm.create"] and trace.stop_reason == "stop"
    assert "reminder" not in trace.steps[-1]
