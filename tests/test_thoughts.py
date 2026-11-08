"""Round 16: thoughts and helpers written into SFT trajectories (lifemate/training/thoughts.py). Invented data."""
import json

from lifemate.agent.actions import parse_action
from lifemate.agent.plan import plan_text
from lifemate.io.catalog import Catalog
from lifemate.prompt.builder import THOUGHT_RULES, PromptBuilder, PromptConfig, TrimState, action_text
from lifemate.prompt.history import dumps
from lifemate.training.thoughts import (clean_thought, decision_steps, inject, job_key, parse_teacher, teacher_messages,
                                        tool_blocks, tool_kinds, verify_helper)
from lifemate.training.trajectories import targets

NOW = "2026-10-01T19:30:00+07:00"


def _tool(name, kind, props=None, required=()):
    return {"name": name, "kind": kind, "description": name, "returns": "",
            "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}


CAT = Catalog({"apps": [
    {"id": "banking", "name_vi": "Ngân hàng", "tools": [
        _tool("banking.get_balance", "read"),
        _tool("banking.transfer", "write", {"amount": {"type": "integer"}, "to": {"type": "string"}}, ["amount", "to"])]},
    {"id": "alarm", "name_vi": "Báo thức", "tools": [
        _tool("alarm.create", "write", {"time": {"type": "string", "format": "date-time"}}, ["time"])]}]})
APPS = {"banking": {"tools": ["banking.get_balance", "banking.transfer"]}, "alarm": {"tools": ["alarm.create"]}}
SAMPLE = {"id": "t1", "context": {"current_time": NOW, "timezone": "Asia/Ho_Chi_Minh", "installed_apps": APPS},
          "history": []}


def _row(actions_results, plan=True):
    conv = PromptBuilder(CAT, PromptConfig(plan=plan)).build(SAMPLE, {}, ["nếu đủ tiền thì chuyển mẹ 500 nghìn"])
    if plan:
        conv.add_action(plan_text("nếu đủ tiền thì chuyển mẹ 500 nghìn", "act", ["banking.get_balance"]))
    for (name, args), result in actions_results:
        conv.add_action(action_text(name, args))
        if result is not None:
            conv.add_result(result)
    messages = conv.messages()
    return {"id": "t1", "plan": plan, "messages": messages, "targets": targets(messages)}


def test_tool_kinds_and_blocks():
    row = _row([])
    kinds = tool_kinds(row["messages"][0]["content"])
    assert kinds["banking.get_balance"] == "read" and kinds["banking.transfer"] == "write"
    block = tool_blocks(row["messages"][0]["content"], {"banking.transfer"})
    assert block.startswith("banking.transfer [write]") and "amount" in block and "alarm.create" not in block


def test_decision_steps():
    read = (("banking.get_balance", {}), {"balance": 300000})
    stop = (("stop", {}), None)
    write = (("banking.transfer", {"amount": 500000, "to": "Mẹ"}), {"ok": True})
    row = _row([read, stop])
    assert decision_steps(row) == [len(row["messages"]) - 1]  # stop after a read: the condition was false
    row = _row([read, write, stop])
    i_write = next(i for i, m in enumerate(row["messages"]) if '"banking.transfer"' in (m.get("content") or ""))
    assert decision_steps(row) == [i_write]  # the stop after a write gets nothing
    assert decision_steps(_row([stop])) == [len(_row([stop])["messages"]) - 1]  # nothing done at all


def test_teacher_prompt_holds_the_steps_and_the_action():
    read = (("banking.get_balance", {}), {"balance": 300000})
    row = _row([read, (("stop", {}), None)])
    msgs = teacher_messages(row, decision_steps(row)[0])
    text = msgs[1]["content"]
    assert "300000" in text and "# Correct next action" in text and '"stop"' in text.split("# Correct next action")[1]
    assert "# Clean request\nnếu đủ tiền" in text and "banking.get_balance [read]" in text
    assert job_key(msgs) == job_key(json.loads(json.dumps(msgs)))


def test_parse_and_clean():
    assert parse_teacher('{"thought": "Balance 300000 < 500000, so no transfer.", "helper": null}') == \
        {"thought": "Balance 300000 < 500000, so no transfer.", "helper": None}
    p = parse_teacher('x {"thought": "Alarm 150 min from now.", "helper": {"name": "local.time", '
                      '"arguments": {"base": "now", "add_minutes": 150}}} y')
    assert p["helper"]["name"] == "local.time"
    assert parse_teacher('{"thought": "", "helper": null}') is None and parse_teacher("no json") is None
    assert len(clean_thought("word " * 100)) <= 240
    # the grammar's thought string has no escapes: no double quote, backslash or control character may remain
    cleaned = clean_thought('Event "Họp nhóm"\tat 9h\\10h\x01.')
    assert cleaned == "Event 'Họp nhóm' at 9h/10h ." and json.dumps(cleaned, ensure_ascii=False)[1:-1] == cleaned


def test_verify_helper():
    action = {"time": "2026-10-01T22:00:00+07:00"}
    ok = verify_helper({"name": "local.time", "arguments": {"base": "now", "add_minutes": 150}}, action, NOW)
    assert ok and ok["result"]["datetime"] == "2026-10-01T22:00:00+07:00"
    assert verify_helper({"name": "local.time", "arguments": {"base": "now", "add_minutes": 120}}, action, NOW) is None
    assert verify_helper({"name": "local.calc", "arguments": {"expression": "3 * 10000"}}, {"amount": 30000}, NOW)
    assert verify_helper({"name": "local.calc", "arguments": {"expression": "3 * 15000"}}, {"amount": 30000}, NOW) is None


def test_inject_thought_and_helper():
    alarm = (("alarm.create", {"time": "2026-10-01T22:00:00+07:00"}), {"ok": True, "id": "alm_01"})
    read = (("banking.get_balance", {}), {"balance": 300000})
    row = _row([read, (("stop", {}), None)])
    i_stop = decision_steps(row)[0]
    out = inject(row, {i_stop: {"thought": "Balance 300000 < 500000: not enough, so nothing to transfer.",
                                "helper": None}})
    assert THOUGHT_RULES in out["messages"][0]["content"] and len(out["messages"]) == len(row["messages"])
    assert out["messages"][i_stop]["content"] == action_text(
        "stop", {}, "Balance 300000 < 500000: not enough, so nothing to transfer.")
    assert out["targets"] == targets(out["messages"]) and i_stop in out["targets"]

    row = _row([alarm, (("stop", {}), None)])
    i_alarm = decision_steps(row)[0]
    helper = verify_helper({"name": "local.time", "arguments": {"base": "now", "add_minutes": 150}},
                           {"time": "2026-10-01T22:00:00+07:00"}, NOW)
    out = inject(row, {i_alarm: {"thought": "Wake in 2.5 hours from 19:30.", "helper": {"name": "local.time", **helper}}})
    m = out["messages"]
    assert len(m) == len(row["messages"]) + 2
    helper_action = parse_action(m[i_alarm]["content"])
    assert helper_action.kind == "internal" and helper_action.thought == "Wake in 2.5 hours from 19:30."
    assert m[i_alarm + 1] == {"role": "tool", "content": dumps(helper["result"])}
    assert m[i_alarm + 2]["content"] == row["messages"][i_alarm]["content"]  # the write itself is unchanged
    assert {i_alarm, i_alarm + 2} <= set(out["targets"]) and out["helpers"] == 1


def test_injected_system_equals_inference_prompt():
    row = _row([(("stop", {}), None)])
    out = inject(row, {})
    want = PromptBuilder(CAT, PromptConfig(plan=True, thought=True)).system_text(SAMPLE, TrimState())
    assert out["messages"][0]["content"] == want


def test_helper_arguments_follow_the_grammar():
    from lifemate.training.thoughts import helper_arguments
    assert list(helper_arguments("local.time", {"add_minutes": "150", "base": "now"})) == ["base", "add_minutes"]
    assert helper_arguments("local.time", {"add_minutes": 30}) == {"base": "now", "add_minutes": 30}
    assert helper_arguments("local.time", {"base": "now", "add_hours": 0, "set_time": "07:30"}) == \
        {"base": "now", "set_time": "07:30"}
    assert helper_arguments("local.time", {"base": "now", "set_time": "7h30"}) is None
    assert helper_arguments("local.time", {"base": "now", "minutes": 5}) is None  # unknown parameter
    assert helper_arguments("local.calc", {"expression": "3*10000"}) == {"expression": "3*10000"}
    assert helper_arguments("local.calc", {}) is None


def test_teacher_sees_rules_and_every_installed_tool():
    row = _row([(("stop", {}), None)])
    text = teacher_messages(row, decision_steps(row)[0])[1]["content"]
    installed = text.split("# Installed apps\n")[1].split("\n\n")[0]
    assert "banking.transfer [write]" in installed and "alarm.create [write]" in installed
    assert "# Assistant rules\n- " in text


def test_filler_and_language_filters():
    assert parse_teacher('{"thought": "Name given. All required parameters are present.", "helper": null}') == \
        {"thought": "Name given.", "helper": None}
    assert parse_teacher('{"thought": "Tắt đèn bếp vì không có máy lạnh đang bật ở đó.", "helper": null}') is None
    assert parse_teacher('{"thought": "Found 1 contact for \'Bác Ba\' in the list.", "helper": null}')
