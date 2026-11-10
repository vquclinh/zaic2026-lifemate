"""Round 19: pm_hour, and the rules asked when the model answers stop. stop_retry (a turned-down read is run again with the value of
the one listed item the request names) and order_checkout (one reminder when the request says to order and a cart
of this turn is unpaid). Invented data."""
from conftest import needs_data

from lifemate.agent.rules import Rules
from lifemate.io.catalog import Catalog


def _tool(name, kind, required=()):
    props = {k: {"type": "string"} for k in required}
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": list(required), "properties": props}}


CAT = Catalog({"apps": [
    {"id": "stocks", "name_vi": "Chứng khoán", "tools": [_tool("stocks.get_quote", "read", ["symbol"]),
                                                         _tool("stocks.get_portfolio", "read"),
                                                         _tool("stocks.place_order", "write", ["symbol"])]},
    {"id": "market", "name_vi": "Đi chợ", "tools": [_tool("market.search", "read"), _tool("market.add_to_cart", "write"),
                                                    _tool("market.checkout", "write")]},
]})
SAMPLE = {"id": "r1", "context": {"current_time": "2026-10-01T09:00:00+07:00"}, "history": []}
NOT_FOUND = {"ok": True, "done": False, "message": "không tìm thấy mã 'SMX'"}
PORTFOLIO = {"ok": True, "holdings": [{"symbol": "ZSM", "name": "CTCP Sao Mai", "quantity": 100},
                                      {"symbol": "ZBL", "name": "Ngân hàng TMCP Bình Lâm", "quantity": 50}]}
OK = {"ok": True}


def _relisted(text, enabled=("failed_relist", "stop_retry")):
    r = Rules(CAT, SAMPLE, text, list(enabled))
    quote = {"name": "stocks.get_quote", "arguments": {"symbol": "SMX"}}
    r.record(quote, NOT_FOUND)
    follow = r.after(quote, NOT_FOUND)
    r.record(follow.call, PORTFOLIO)
    return r


def test_stop_retry_runs_the_read_again_with_the_named_item():
    r = _relisted("Coi giá Sao Mai giúp em, lên trên năm chục thì bán.")
    act = r.at_stop()
    assert act.rule == "stop_retry" and act.kind == "insert"
    assert act.call == {"name": "stocks.get_quote", "arguments": {"symbol": "ZSM"}}
    assert r.at_stop() is None                                                   # only once


def test_stop_retry_left_alone():
    assert _relisted("Coi giá cổ phiếu giúp em.").at_stop() is None              # no listed name in the request
    assert _relisted("Coi giá Sao Mai giúp em.", ("failed_relist",)).at_stop() is None   # switched off
    r = _relisted("Coi giá Sao Mai giúp em.")
    r.record({"name": "stocks.get_quote", "arguments": {"symbol": "ZSM"}}, {"ok": True, "price": 50})
    assert r.at_stop() is None                                                   # the model already got it


def test_stop_retry_uses_the_last_reply_about_the_app_for_a_write():
    history = [{"role": "user", "audio": "u1.wav"},
               {"role": "assistant", "text": "Dạ còn 100 cổ ZSM, giá đang 41.000 ạ.",
                "tool_calls": [{"name": "stocks.get_portfolio", "arguments": {}}], "tool_results": [PORTFOLIO]}]
    r = Rules(CAT, dict(SAMPLE, history=history), "Bán chỗ đó đi, giữ lại hai chục.", ["stop_retry"])
    order = {"name": "stocks.place_order", "arguments": {"symbol": "SMX", "side": "sell", "quantity": 80}}
    r.record(order, NOT_FOUND)
    act = r.at_stop()
    assert act.call == {"name": "stocks.place_order", "arguments": {"symbol": "ZSM", "side": "sell", "quantity": 80}}


def test_stop_retry_keeps_the_kind_of_an_id_and_skips_ended_items():
    listing = {"ok": True, "lots": [{"id": "lot_7", "name": "Bãi Hoa Sen"}]}
    r = Rules(CAT, SAMPLE, "Kết thúc lượt gửi ở bãi Hoa Sen nha.", ["stop_retry"])
    r.record({"name": "stocks.get_portfolio", "arguments": {}}, listing)
    r.record({"name": "stocks.get_quote", "arguments": {"symbol": "park_1"}},
             {"ok": True, "done": False, "message": "không tìm thấy phiên park_1"})
    assert r.at_stop() is None                                                   # "lot_7" is not a "park_" ID
    r = _relisted("Coi giá Sao Mai giúp em.")
    r.turn_log = [(c, dict(res, message="phiên đã kết thúc") if res is NOT_FOUND else res) for c, res in r.turn_log]
    assert r.at_stop() is None                                                   # ended, not unknown


def _cart(text, checkout=False, enabled=("order_checkout",)):
    r = Rules(CAT, SAMPLE, text, list(enabled))
    r.record({"name": "market.search", "arguments": {}}, {"ok": True, "products": [{"id": "p1", "name": "Bí đỏ"}]})
    r.record({"name": "market.add_to_cart", "arguments": {"product_id": "p1"}}, OK)
    if checkout:
        r.record({"name": "market.checkout", "arguments": {}}, OK)
    return r


def test_order_checkout_reminds_once():
    r = _cart("Tìm bí đỏ rồi đặt mua hai quả giúp chị.")
    act = r.at_stop()
    assert act.rule == "order_checkout" and act.kind == "block" and "market.checkout" in act.feedback
    assert r.at_stop() is None                                                   # only once


def test_order_checkout_left_alone():
    assert _cart("Bỏ hai quả bí đỏ vô giỏ giúp chị.").at_stop() is None          # only the cart was asked
    assert _cart("Đặt mua hai quả bí đỏ nha.", checkout=True).at_stop() is None   # already paid
    assert _cart("Đặt mua hai quả bí đỏ nha.", enabled=()).at_stop() is None     # switched off
    r = _cart("Đặt mua hai quả bí đỏ nha.", checkout=True)
    r.record({"name": "market.add_to_cart", "arguments": {"product_id": "p1"}}, OK)
    assert r.at_stop().rule == "order_checkout"                                  # added again after paying


class _StopOnly:
    """Rules stand-in: nothing before or after a call; one action when the model first answers stop."""

    def __init__(self, action):
        self.action, self.fired = action, []

    def before(self, call):
        return None

    def record(self, call, result):
        pass

    def after(self, call, result):
        return None

    def at_stop(self):
        act, self.action = self.action, None
        return act


def _loop(train, script, action):
    import json as _json

    from lifemate.agent.loop import AgentConfig, run_agent
    from lifemate.guard import Guard, GuardConfig
    from lifemate.llm.base import ScriptedLLM
    from lifemate.prompt import IdIndex, PromptBuilder
    split, catalog, zaic = train
    s = next(x for x in split.samples if "alarm" in x["context"]["installed_apps"] and not x.get("history"))
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    conv = PromptBuilder(catalog).build(s, {}, ["x"])
    llm = ScriptedLLM([_json.dumps({"name": n, "arguments": {}}) for n in script])
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(), rules=_StopOnly(action))
    return trace, conv


@needs_data
def test_loop_runs_a_stop_insert_and_lets_the_model_go_on(train):
    from lifemate.agent.rules import RuleAction
    read = next(t for t in train[1].tools if t.startswith("alarm.") and train[1].kind(t) == "read"
                and not train[1].required_params(t))
    trace, _ = _loop(train, ["stop", "stop"], RuleAction("stop_retry", "insert", call={"name": read, "arguments": {}}))
    assert [c["name"] for c in trace.calls] == [read] and trace.stop_reason == "stop"
    assert trace.steps[1]["rule"]["kind"] == "stop" and len(trace.steps) == 3


@needs_data
def test_loop_answers_a_stop_block_with_feedback_once(train):
    from lifemate.agent.rules import RuleAction
    trace, conv = _loop(train, ["stop", "stop"], RuleAction("order_checkout", "block", feedback="stop not executed: x"))
    assert trace.stop_reason == "stop" and trace.calls == [] and len(trace.steps) == 2
    assert sum("stop not executed: x" in str(m.get("content")) for m in conv.messages()) == 1


def test_pm_hour_moves_a_morning_hour_when_every_clock_is_afternoon():
    cat = Catalog({"apps": [{"id": "notes", "name_vi": "Nhắc", "tools": [_tool("notes.remind", "write", ["time"])]}]})
    call = {"name": "notes.remind", "arguments": {"time": "2026-10-02T03:40:00+07:00", "content": "đi chợ"}}
    act = Rules(cat, SAMPLE, "Nhắc tôi lúc bốn giờ chiều mai đi chợ, trước hai mươi phút.", ["pm_hour"]).before(call)
    assert act.rule == "pm_hour" and act.call["arguments"]["time"] == "2026-10-02T15:40:00+07:00"
    for text in ("Phòng tối om, ba giờ nhắc tôi đi chợ.",          # "tối om" is dark, not evening
                 "Bốn giờ chiều đi chợ, sáng mai nhắc tôi nha."):    # a morning word
        assert Rules(cat, SAMPLE, text, ["pm_hour"]).before(call) is None
    # the evening said in an earlier turn ("tối mai ... tám giờ") counts, unless the data shows that morning time
    r = Rules(cat, SAMPLE, "Nhắc tôi trước giờ đó một tiếng nha.", ["pm_hour"], {0: "Tối mai tám giờ có khách nha."})
    assert r.before(call).call["arguments"]["time"] == "2026-10-02T15:40:00+07:00"
    r = Rules(cat, SAMPLE, "Nhắc tôi trước giờ đó một tiếng nha.", ["pm_hour"], {0: "Tối mai tám giờ có khách nha."})
    r.record({"name": "notes.remind", "arguments": {}}, {"ok": True, "items": [{"time": "2026-10-02T04:40:00+07:00"}]})
    assert r.before(call) is None
    assert Rules(cat, SAMPLE, "Bốn giờ chiều mai đi chợ.", []).before(call) is None   # switched off


ASK = "sys.ask_missing_info"
CAT2 = Catalog({"apps": [
    {"id": "todo", "name_vi": "Việc", "tools": [_tool("todo.add", "write", ["title"])]},
    {"id": "garage", "name_vi": "Bãi xe", "tools": [_tool("garage.sessions", "read"),
                                                    _tool("garage.end_session", "write", ["session_id"])]},
    {"id": "sys", "name_vi": "Hệ thống", "tools": [_tool(ASK, "meta", ["tool_name"])]},
]})


def test_ask_after_done_blocks_an_ask_for_what_was_just_done():
    r = Rules(CAT2, SAMPLE, "Thêm việc thu tiền nhé.", ["ask_after_done"])
    r.record({"name": "todo.add", "arguments": {"title": "Thu tiền"}}, {"ok": True, "id": "t1"})
    ask = {"name": ASK, "arguments": {"tool_name": "todo.add", "params": ["title"]}}
    act = r.before(ask)
    assert act.rule == "ask_after_done" and act.kind == "block"
    assert r.before(ask) is None                                                 # only once
    r = Rules(CAT2, SAMPLE, "Thêm việc thu tiền nhé.", ["ask_after_done"])
    r.record({"name": "todo.add", "arguments": {"title": "Thu tiền"}}, {"ok": True, "id": "t1"})
    assert r.before({"name": ASK, "arguments": {"tool_name": "todo.add", "params": ["due"]}}) is None  # not set yet


def test_already_done_reads_the_status_a_write_result_shows():
    history = [{"role": "user", "audio": "u1.wav"},
               {"role": "assistant", "text": "Đã kết thúc ạ.",
                "tool_calls": [{"name": "garage.end_session", "arguments": {"session_id": "s_1"}}],
                "tool_results": [{"ok": True, "session": {"id": "s_1", "status": "ended"}}]}]
    r = Rules(CAT2, dict(SAMPLE, history=history), "Kết thúc lượt gửi xe giùm nha.", ["already_done"])
    act = r.before({"name": "garage.end_session", "arguments": {"session_id": "s_1"}})
    assert act.rule == "already_done" and act.kind == "block"
