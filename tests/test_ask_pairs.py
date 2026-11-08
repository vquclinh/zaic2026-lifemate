"""Round 16, step 2c: counterfactual ask twins (lifemate/training/ask_pairs.py). Invented data."""
import json
import random

from lifemate.agent.actions import parse_action
from lifemate.agent.plan import plan_text
from lifemate.io.catalog import ASK_TOOL, Catalog
from lifemate.prompt.builder import THOUGHT_RULES, PromptBuilder, PromptConfig, action_text
from lifemate.training.ask_pairs import candidates, has, make_twin, new_id
from lifemate.training.thoughts import inject
from lifemate.training.trajectories import targets

NOW = "2026-10-01T19:30:00+07:00"


def _tool(name, kind, props=None, required=()):
    return {"name": name, "kind": kind, "description": name, "returns": "",
            "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}


CAT = Catalog({"apps": [
    {"id": "contacts", "name_vi": "Danh bạ", "tools": [_tool("contacts.search", "read", {"query": {"type": "string"}})]},
    {"id": "sms", "name_vi": "SMS", "tools": [
        _tool("sms.send", "write", {"contact_id": {"type": "string"}, "content": {"type": "string"}},
              ["contact_id", "content"])]},
    {"id": "alarm", "name_vi": "Báo thức", "tools": [
        _tool("alarm.create", "write", {"time": {"type": "string"}}, ["time"])]}]})
APPS = {"contacts": {"tools": ["contacts.search"]}, "sms": {"tools": ["sms.send"]}, "alarm": {"tools": ["alarm.create"]}}
LAN = {"ok": True, "contacts": [{"id": "c_03", "name": "Lan", "relation": "bạn", "phone": "0912345678"},
                                {"id": "c_05", "name": "Hùng", "relation": "sếp", "phone": "0987654321"}]}


def _row(request, steps, history=()):
    sample = {"id": "t1", "context": {"current_time": NOW, "timezone": "Asia/Ho_Chi_Minh", "installed_apps": APPS},
              "history": list(history)}
    conv = PromptBuilder(CAT, PromptConfig(plan=True)).build(sample, {}, [request])
    conv.add_action(plan_text(request, "act", [n for (n, _), _ in steps]))
    for (name, args), result in steps:
        conv.add_action(action_text(name, args))
        if result is not None:
            conv.add_result(result)
    conv.add_action(action_text("stop", {}))
    messages = conv.messages()
    return {"id": "t1", "plan": True, "messages": messages, "targets": targets(messages)}


SEND = (("sms.send", {"contact_id": "c_03", "content": "tối nay ăn cơm nhà"}), {"ok": True})
SEARCH = (("contacts.search", {"query": "Lan"}), LAN)


def test_twin_turns_the_last_write_into_an_ask():
    row = _row("Nhắn cho Lan là tối nay ăn cơm nhà nhé.", [SEARCH, SEND])
    points = candidates(row)
    assert len(points) == 1 and points[0]["param"] == "contact_id" and points[0]["id"] == "c_03"
    twin = make_twin(row, points[0], random.Random(0), thought=False)
    m = twin["messages"]
    ask = parse_action(m[-1]["content"])
    assert ask.name == ASK_TOOL and ask.arguments == {"tool_name": "sms.send", "params": ["contact_id"]}
    assert twin["targets"] == [len(m) - 1] and m[:-2] == row["messages"][:len(m) - 2]
    listed = json.loads(m[-2]["content"])["contacts"]
    lans = [c for c in listed if c["name"] == "Lan"]
    assert len(lans) == 2 and {c["id"] for c in lans} == {"c_03", "c_06"} and lans[0]["phone"] != lans[1]["phone"]
    assert THOUGHT_RULES not in m[0]["content"]


def test_twin_of_a_thought_row_has_a_thought_and_the_rules():
    row = inject(_row("Nhắn cho Lan là tối nay ăn cơm nhà nhé.", [SEARCH, SEND]), {})
    twin = make_twin(row, candidates(row)[0], random.Random(0), thought=True)
    assert THOUGHT_RULES in twin["messages"][0]["content"]
    assert "'Lan'" in parse_action(twin["messages"][-1]["content"]).thought


def test_no_twin_when_the_ask_would_be_wrong():
    assert not candidates(_row("Nhắn cho tất cả mọi người tên Lan là tối nay ăn cơm nhà.", [SEARCH, SEND]))
    assert not candidates(_row("Nhắn cho người liên hệ đầu tiên là tối nay ăn cơm nhà.", [SEARCH, SEND]))
    assert not candidates(_row("Nhắn cho Lan số 0912345678 là tối nay ăn cơm nhà.", [SEARCH, SEND]))
    assert not candidates(_row("Nhắn cho chị ấy là tối nay ăn cơm nhà.", [SEARCH, SEND]))  # not chosen by name
    alarm = (("alarm.create", {"time": "2026-10-02T06:00:00+07:00"}), {"ok": True, "id": "alm_01"})
    assert not candidates(_row("Nhắn cho Lan là tối nay ăn cơm nhà, rồi đặt báo thức 6 giờ.", [SEARCH, SEND, alarm]))


def test_ids_and_word_matching():
    assert new_id("c_03", {"c_03", "c_05"}, random.Random(0)) == "c_06"
    long = new_id("c_4410", {"c_4410"}, random.Random(0))
    assert long.startswith("c_") and len(long) == 6 and long != "c_4410"
    assert new_id("light_bedroom2", set(), random.Random(0)) is None
    assert has("Lan", "nhắn cho lan nhé") and not has("an", "nhắn cho lan nhé") and has("Sếp Dũng", "báo sep dung")
