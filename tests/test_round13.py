"""Round 13: rules on by default, and the three LLM layers of lifemate/agent/layers.py (self-correction rewrite, item
check, retrieved examples). Every sentence here is invented."""
import json
from pathlib import Path

import pytest
from conftest import needs_data
from test_round12 import CAT, C, _hist, _sample

from lifemate.agent.layers import (
    ExamplePool,
    ItemCheck,
    needs_rewrite,
    parse_rewrite,
    render_examples,
    rewrite_messages,
    rewrite_schema,
    rewritten_nbest,
)
from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.rules import RULE_NAMES, Rules
from lifemate.config import DEFAULT_RULES, load_config
from lifemate.guard import Guard, GuardConfig
from lifemate.llm.base import Candidate, ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder


# =====================================================================================================================
# rules are the default
# =====================================================================================================================
def test_rules_on_by_default_and_can_be_switched_off():
    off = {"empty_relax", "sell_held", "wallet_short"}  # rounds 31-32: off by default (config.py says why)
    assert tuple(DEFAULT_RULES) == tuple(r for r in RULE_NAMES if r not in off)
    assert load_config(None).agent.rules == [r for r in RULE_NAMES if r not in off]
    assert load_config(None, ["agent.rules=[]"]).agent.rules == []
    assert load_config(None, ["agent.rules=[produce]"]).agent.rules == ["produce"]
    c = load_config(None)
    assert (c.agent.self_correct, c.agent.item_check, c.prompt.examples) == (False, False, 0)  # new layers: off


# =====================================================================================================================
# 1. self-correction rewrite
# =====================================================================================================================
@pytest.mark.parametrize("text", [
    "Đặt báo thức sáu giờ, à không, sáu giờ rưỡi nha",
    "Nhắn cho Vinh, ấy nhầm, cho Khang là tối nay họp",
    "Tắt đèn phòng khách, à thôi, tắt quạt thôi",
    "Bật máy lọc nước đi... mà thôi thôi, để mai",
    "Gọi chú Tư, ờ mà thôi, gọi cô Năm",
    "Chuyển ba trăm, à lộn, bốn trăm cho Nhung",
    "Hẹn ở quán Mộc, chứ không phải quán Sen",
    "Đặt bàn sáu người, ơ không, tám người",
    "Hủy lịch nha khoa đi, à quên, dời qua thứ sáu",
    "Anh nói nhầm, số phòng là mười hai",
    "Không phải chiều nay mà là sáng mai nhé",
])
def test_needs_rewrite(text):
    assert needs_rewrite(text)


@pytest.mark.parametrize("text", [
    "", "Chuyển cho chị Hạnh năm trăm nghìn nha", "Mai có mưa không em", "Không cần bật quạt đâu",
    "Nhắc tôi uống thuốc lúc tám giờ", "Thôi được rồi, đặt xe lúc bảy giờ", "Tìm quán phở gần đây không quá xa",
])
def test_needs_rewrite_rejects(text):
    assert not needs_rewrite(text)


def test_rewrite_prompt_and_schema():
    m = rewrite_messages("Gọi Vinh, à không, gọi Khang")
    assert m[0]["role"] == "system" and m[1] == {"role": "user", "content": "Gọi Vinh, à không, gọi Khang"}
    assert rewrite_schema()["required"] == ["request"]


@pytest.mark.parametrize("raw, original, out", [
    ('{"request": "Gọi Khang"}', "Gọi Vinh, à không, gọi Khang", "Gọi Khang"),
    ('{"request": "  Đặt   bàn tám người "}', "Đặt bàn sáu người, ơ không, tám người", "Đặt bàn tám người"),
    ('{"request": "Gọi Vinh, à không, gọi Khang."}', "Gọi Vinh, à không, gọi Khang", None),  # unchanged
    ('{"request": ""}', "Gọi Vinh, à không, gọi Khang", None),
    ('not json', "Gọi Vinh, à không, gọi Khang", None),
    ('{"text": "Gọi Khang"}', "Gọi Vinh, à không, gọi Khang", None),
    ('{"request": "' + "x" * 80 + '"}', "Gọi Vinh, à không, gọi Khang", None),  # much longer: not a rewrite
])
def test_parse_rewrite(raw, original, out):
    assert parse_rewrite(raw, original) == out


def test_rewritten_nbest_puts_the_rewrite_first():
    assert rewritten_nbest("Gọi Khang", ["Gọi Vinh, à không, gọi Khang", "Gọi Vinh à không gọi Khan"]) == \
        ["Gọi Khang", "Gọi Vinh, à không, gọi Khang", "Gọi Vinh à không gọi Khan"]
    assert rewritten_nbest("Gọi Khang", ["gọi khang", "Gọi Vinh"]) == ["Gọi Khang", "Gọi Vinh"]  # no duplicate


# =====================================================================================================================
# 2. item check
# =====================================================================================================================
BIKES = {"ok": True, "bikes": [{"id": "bike_11", "name": "Xe điện Hồ Sen", "price": 20000},
                               {"id": "bike_12", "name": "Xe thể thao Hồ Sen", "price": 25000},
                               {"id": "bike_13", "name": "Xe thường Cầu Đá", "price": 10000}]}


def _check(answer, history=(), recorded=None, max_items=12):
    recorded = ((C("bike_rental.find_bikes"), BIKES),) if recorded is None else recorded
    rules = Rules(CAT, _sample(history), "", [])
    for call, result in recorded:
        rules.record(call, result)
    asked = []

    def ask(messages, schema):
        asked.append((messages, schema))
        return answer

    return ItemCheck(CAT, rules._listed, ask, max_items), asked


def test_item_check_switches_to_the_named_item():
    check, asked = _check('{"id": "bike_12"}')
    call, note = check.check([{"role": "assistant", "content": "x"}], C("bike_rental.reserve", bike_id="bike_11"))
    assert call == C("bike_rental.reserve", bike_id="bike_12") and note["changed"]
    messages, schema = asked[0]
    assert schema["properties"]["id"]["enum"] == ["bike_11", "bike_12", "bike_13"]
    assert messages[-1]["role"] == "user" and "bike_rental.reserve" in messages[-1]["content"]
    assert "Xe thể thao Hồ Sen" in messages[-1]["content"]  # the options show the items


@pytest.mark.parametrize("answer", ['{"id": "bike_11"}', '{"id": "bike_99"}', "garbage", ""])
def test_item_check_keeps_the_call(answer):
    check, _ = _check(answer)
    call, note = check.check([], C("bike_rental.reserve", bike_id="bike_11"))
    assert call == C("bike_rental.reserve", bike_id="bike_11") and not note["changed"]


def test_item_check_targets():
    check, asked = _check('{"id": "bike_12"}')
    assert check.check([], C("bike_rental.find_bikes")) is None  # a read
    assert check.check([], C("sys.ask_missing_info", tool_name="bike_rental.reserve", params=["bike_id"])) is None
    assert check.check([], C("bike_rental.reserve", bike_id="bike_77")) is None  # not listed: the guard's business
    assert check.check([], C("tasks.add", title="x")) is None  # no ID argument
    assert asked == []
    one = {"ok": True, "bikes": [BIKES["bikes"][0]]}
    check, asked = _check('{"id": "bike_11"}', recorded=((C("bike_rental.find_bikes"), one),))
    assert check.check([], C("bike_rental.reserve", bike_id="bike_11")) is None and asked == []  # one item only
    check, asked = _check('{"id": "bike_12"}', max_items=2)
    assert check.check([], C("bike_rental.reserve", bike_id="bike_11")) is None  # listing too long
    hist = _hist([(C("bike_rental.find_bikes"), BIKES)])
    check, asked = _check('{"id": "bike_13"}', history=hist, recorded=())
    assert check.check([], C("bike_rental.reserve", bike_id="bike_11"))[0]["arguments"]["bike_id"] == "bike_13"


# =====================================================================================================================
# 3. retrieved examples
# =====================================================================================================================
POOL = ExamplePool([
    {"id": "a", "text": "Giữ giúp tôi chiếc xe điện ở trạm Hồ Sen nha",
     "calls": [C("bike_rental.find_bikes", near="Hồ Sen"), C("bike_rental.reserve", bike_id="bike_1")]},
    {"id": "b", "text": "Mai bảy giờ nhắc tôi đi chợ",
     "calls": [C("tasks.add", title="Đi chợ", due="2026-10-02T07:00:00+07:00")]},
    {"id": "c", "text": "Gọi cho chú Tư giùm", "calls": [C("contacts.search", query="Chú Tư"),
                                                      C("phone.call", contact_id="c_1")]},
    {"id": "d", "text": "Giữ chiếc xe thể thao ở trạm Cầu Đá", "calls": []},  # no call: never shown
])


def test_pool_finds_the_closest_installed_requests():
    tools = {"bike_rental.find_bikes", "bike_rental.reserve", "tasks.add"}
    found = POOL.nearest("giữ cho tôi chiếc xe điện trạm Hồ Sen", tools, 2)
    assert found[0]["id"] == "a" and "d" not in [e["id"] for e in found]
    assert all(e["id"] != "c" for e in POOL.nearest("gọi chú Tư", tools, 3))  # phone / contacts not installed
    assert [e["id"] for e in POOL.nearest("giữ xe điện Hồ Sen", tools, 2, exclude="a")] != ["a"]
    assert POOL.nearest("x", tools, 0) == []


def test_render_examples():
    assert render_examples([]) == ""
    text = render_examples(POOL.nearest("nhắc tôi đi chợ lúc bảy giờ", {"tasks.add"}, 1))
    assert text.startswith("# Similar requests") and "Mai bảy giờ nhắc tôi đi chợ" in text
    assert 'tasks.add {"title": "Đi chợ"' in text and "never copy them" in text


def test_prompt_shows_examples_before_the_final_request():
    s = {"id": "x", "context": {"current_time": "2026-10-01T09:00:00+07:00", "installed_apps": {}}, "history": []}
    conv = PromptBuilder(CAT).build(s, {}, ["nhắc tôi đi chợ"], examples="# Similar requests\n- Request: r")
    user = conv.messages()[1]["content"]
    assert user.index("# Similar requests") < user.index("# Final request")
    plain = PromptBuilder(CAT).build(s, {}, ["nhắc tôi đi chợ"]).messages()[1]["content"]
    assert "# Similar requests" not in plain


@needs_data
def test_pool_from_train_never_holds_dev_or_unseen(train):
    split, _, _ = train
    def ids(name):
        return (Path(__file__).resolve().parents[1] / "eval" / "splits" / name).read_text().split()

    fit = ids("train_fit_seen.txt")
    held = set(ids("train_dev.txt")) | set(ids("train_dev_unseen.txt"))
    pool = ExamplePool.from_split(split, fit)
    assert pool.rows and not {r["id"] for r in pool.rows} & held


# =====================================================================================================================
# the loop with the item check (real train data)
# =====================================================================================================================
def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


@needs_data
def test_loop_item_check_changes_the_executed_call(train):
    split, catalog, zaic = train
    s = next(x for x in split.samples if "bike_rental" in x["context"]["installed_apps"] and not x.get("history"))
    env = zaic.tool_env(s["id"])
    listing = env.call("bike_rental.find_bikes", {})  # what the loop will read (a fresh env gives the same)
    env = zaic.tool_env(s["id"])
    bikes = [b["id"] for b in listing.get("bikes") or []]
    if len(bikes) < 2:
        pytest.skip("this sample lists fewer than two bikes")
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    conv = PromptBuilder(catalog).build(s, {}, ["giữ cho tôi một chiếc xe"])
    llm = ScriptedLLM([_call("bike_rental.find_bikes"), _call("bike_rental.reserve", bike_id=bikes[0]), _call("stop")])
    rules = Rules(catalog, s, "", [])
    check = ItemCheck(catalog, rules._listed, lambda m, schema: json.dumps({"id": bikes[1]}))
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(), rules=rules, item_check=check)
    assert [c["arguments"].get("bike_id") for c in trace.calls] == [None, bikes[1]]
    assert [c for c in env.get_tool_calls()] == trace.calls  # every executed call is in the submission
    assert trace.steps[1]["item_check"]["changed"]
    shown = [m["content"] for m in conv.messages() if m["role"] == "assistant"]
    assert bikes[1] in shown[-2] or bikes[1] in shown[-1]  # the conversation shows the call that was made


class _LayerLLM(ScriptedLLM):
    """Answers the rewrite question and the item question by schema, plays the given actions otherwise."""

    def __init__(self, texts, rewrite):
        super().__init__(texts)
        self.rewrite, self.roles = rewrite, []

    def candidates(self, messages, schema, n=1, start=0, role="executor", top_logprobs=None):
        props = (schema or {}).get("properties") or {}
        if set(props) == {"request"}:
            self.roles.append(role)
            return [Candidate(json.dumps({"request": self.rewrite}, ensure_ascii=False))]
        return super().candidates(messages, schema, n, start, role, top_logprobs)


@needs_data
def test_pipeline_rewrites_a_self_correction(train, tmp_path):
    from lifemate.asr import Transcripts
    from lifemate.runtime.pipeline import Agent
    split, _, _ = train
    s = next(x for x in split.samples if not x.get("history"))
    config = load_config(None, ["agent.self_correct=true", "plan.enabled=false"])
    agent = Agent(config, split, _LayerLLM([_call("stop")], "Gọi Khang"))
    heard = "Gọi Vinh, à không, gọi Khang"
    _, record = agent.answer(s, Transcripts(final_nbest=[heard, "Gọi Vinh à không gọi Khan"]))
    assert record["self_correct"]["used"] and agent.llm.roles == ["rewrite"]
    assert "error" not in record
    # no marker: no rewrite call at all
    agent = Agent(config, split, _LayerLLM([_call("stop")], "x"))
    _, record = agent.answer(s, Transcripts(final_nbest=["Gọi Khang giùm"]))
    assert "self_correct" not in record and agent.llm.roles == []
