"""Round 30 rule families (agent/rules30.py), with near misses. Invented data."""
from datetime import date

from lifemate.agent.rules import Rules, days_of_month, resolve_day
from lifemate.agent.rules30 import data_batch, one_named_day
from lifemate.io.catalog import Catalog


def _tool(name, kind, props=(), required=(), refs=None):
    refs = refs or {}
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": list(required),
                           "properties": {k: ({"type": "string", "x-ref": refs[k]} if k in refs else {"type": "string"})
                                          for k in props}}}


CAT = Catalog({"apps": [
    {"id": "calendar", "tools": [_tool("calendar.list_events", "read", ["date_from", "date_to"])]},
    {"id": "public_transit", "tools": [_tool("public_transit.next_departures", "read", ["stop", "route"], ["stop"])]},
    {"id": "stocks", "tools": [_tool("stocks.get_portfolio", "read"),
                               _tool("stocks.place_order", "write", ["symbol", "side", "quantity"], ["symbol"])]},
    {"id": "ewallet", "tools": [_tool("ewallet.get_balance", "read"),
                                _tool("ewallet.pay_qr", "write", ["merchant_id", "amount"], ["merchant_id"])]},
    {"id": "email", "tools": [_tool("email.list", "read"), _tool("email.create_draft", "write", ["to", "body"]),
                              _tool("email.read", "read", ["email_id"], ["email_id"], {"email_id": "email.emails"})]},
    {"id": "grocery", "tools": [_tool("grocery.search", "read", ["query"]),
                                _tool("grocery.add_to_cart", "write", ["product_id", "quantity"]),
                                _tool("grocery.checkout", "write", ["address"])]},
    {"id": "recipes", "tools": [_tool("recipes.search", "read", ["query", "servings"], ["query"])]},
    {"id": "maps", "tools": [_tool("maps.search_place", "read", ["query", "near"], ["query"])]},
    {"id": "contacts", "tools": [_tool("contacts.search", "read", ["query"])]},
    {"id": "video_meeting", "tools": [_tool("video_meeting.list_meetings", "read"),
                                      _tool("video_meeting.join", "write", ["meeting_id"], ["meeting_id"])]},
    {"id": "flights", "tools": [_tool("flights.search", "read", ["origin", "destination", "date"])]},
    {"id": "train_bus_tickets", "tools": [_tool("train_bus_tickets.search", "read",
                                                ["origin", "destination", "date", "type"])]},
]})
RAND = {"current_time": "2026-12-08T15:20:00+07:00", "installed_apps": {"calendar": {}}}  # a Tuesday
SEQ = {"current_time": "2026-10-06T09:00:00+07:00", "installed_apps": {"calendar": {}}}
ALL = ["day_filter", "route_number", "sell_held", "wallet_short", "id_kind", "cart_only", "servings_unsaid",
       "near_seq", "meeting_contacts", "bus_not_train", "flight_code"]


def _rules(text, ctx=RAND, history=()):
    return Rules(CAT, {"id": "x", "context": ctx, "history": list(history)}, text, ALL)


def _call(name, **args):
    return {"name": name, "arguments": args}


def test_batches():
    assert data_batch(SEQ) == "seq" and data_batch(RAND) == "rand"
    assert data_batch({"current_time": "2026-11-20T09:00:00+07:00", "installed_apps": {"calendar": {}}}) == "early"
    assert data_batch({"current_time": "2026-10-06T14:00:00+07:00", "installed_apps": {}}) == "rand"
    assert data_batch({}) is None


def test_one_named_day():
    today = date(2026, 12, 8)  # Tuesday

    def day(text):
        return one_named_day(text, today, days_of_month, resolve_day)
    assert day("Coi giùm mai chị đi nha sĩ mấy giờ") == date(2026, 12, 9)
    assert day("Tối nay tôi có hẹn ai không") == today
    assert day("Thứ sáu này anh rảnh lúc mấy giờ") == date(2026, 12, 11)
    assert day("thứ hai tuần sau có lịch gì") == date(2026, 12, 14)
    assert day("hôm mười lăm có lịch gì không") == date(2026, 12, 15)
    # near misses: a name, two days, a span, no day
    assert day("Nhắn Mai Anh là anh tới trễ") is None
    assert day("tối mai mà kẹt thì dời qua thứ năm") is None
    assert day("cuối tuần này có lịch gì") is None
    assert day("lịch khám răng là lúc nào") is None


def test_day_filter_only_in_the_rand_batch_and_only_without_dates():
    act = _rules("Coi mai cô khám răng mấy giờ").before(_call("calendar.list_events"))
    assert act.kind == "run" and act.call["arguments"] == {"date_from": "2026-12-09", "date_to": "2026-12-09"}
    assert _rules("Coi mai cô khám răng mấy giờ", SEQ).before(_call("calendar.list_events")) is None
    dated = _call("calendar.list_events", date_from="2026-12-10", date_to="2026-12-10")
    assert _rules("Coi mai cô khám răng mấy giờ").before(dated) is None
    assert _rules("Lịch khám răng của cô là khi nào").before(_call("calendar.list_events")) is None


def test_route_number():
    act = _rules("tuyến ba hai mấy giờ có chuyến").before(_call("public_transit.next_departures", stop="Kim Liên",
                                                                      route="Tuyến 32"))
    assert act.call["arguments"] == {"stop": "Kim Liên", "route": "32"}
    assert _rules("x").before(_call("public_transit.next_departures", stop="Kim Liên", route="32")) is None
    assert _rules("x").before(_call("public_transit.next_departures", stop="Bến Thành",
                                    route="Metro Bến Thành Suối Tiên")) is None


def test_sell_held_blocks_once():
    r = _rules("Bán bớt ba trăm cổ cái mã đó")
    r.record(_call("stocks.get_portfolio"), {"ok": True, "holdings": [{"symbol": "QAB", "quantity": 500}]})
    act = r.before(_call("stocks.place_order", symbol="SkyLark", side="sell", quantity=300))
    assert act.kind == "block" and "QAB" in act.feedback
    assert r.before(_call("stocks.place_order", symbol="SkyLark", side="sell", quantity=300)) is None  # once
    r2 = _rules("x")
    r2.record(_call("stocks.get_portfolio"), {"ok": True, "holdings": [{"symbol": "QAB", "quantity": 500}]})
    assert r2.before(_call("stocks.place_order", symbol="qab", side="sell", quantity=300)) is None  # held
    assert r2.before(_call("stocks.place_order", symbol="QXY", side="buy", quantity=100)) is None  # buying
    assert _rules("x").before(_call("stocks.place_order", symbol="QXY", side="sell", quantity=1)) is None  # no listing


def test_wallet_short_uses_the_balance_of_the_history():
    history = [{"role": "user", "text": "Ví còn bao nhiêu?"},
               {"role": "assistant", "text": "Dạ.", "tool_calls": [_call("ewallet.get_balance")],
                "tool_results": [{"ok": True, "balance": 450000}]}]
    r = _rules("Đủ thì trả hết năm trăm, không thì trả phần tôi", history=history)
    act = r.before(_call("ewallet.pay_qr", merchant_id="mc_9", amount=500000))
    assert act.kind == "block" and "450,000" in act.feedback
    assert r.before(_call("ewallet.pay_qr", merchant_id="mc_9", amount=200000)) is None
    assert _rules("x", history=history).before(_call("ewallet.pay_qr", merchant_id="mc_9", amount=450000)) is None
    assert _rules("x").before(_call("ewallet.pay_qr", merchant_id="mc_9", amount=10 ** 9)) is None  # balance unknown


def test_id_kind_blocks_an_id_of_another_collection():
    r = _rules("Đọc lại email nháp giúp em")
    r.record(_call("email.list"), {"ok": True, "emails": [{"id": "ml_31"}, {"id": "ml_32"}]})
    r.record(_call("email.create_draft", to=["a@b.test"], body="hi"), {"ok": True, "draft": {"id": "dr_01"}})
    act = r.before(_call("email.read", email_id="dr_01"))
    assert act.kind == "block" and "ml_31" in act.feedback
    assert r.before(_call("email.read", email_id="ml_32")) is None
    r2 = _rules("x")
    r2.record(_call("email.create_draft", to=["a@b.test"], body="hi"), {"ok": True, "draft": {"id": "dr_01"}})
    assert r2.before(_call("email.read", email_id="dr_01")) is None  # no email listed: nothing to compare with


def test_cart_only():
    r = _rules("Bỏ giỏ hai hộp sữa với túi táo")
    act = r.before(_call("grocery.checkout"))
    assert act.kind == "block"
    assert _rules("Đặt luôn giỏ hàng giao về nhà").before(_call("grocery.checkout")) is None  # ordering said
    r2 = _rules("Bỏ giỏ hai hộp sữa")
    r2.record(_call("grocery.add_to_cart", product_id="gr_4", quantity=2), {"ok": True, "cart": []})
    assert r2.before(_call("grocery.checkout")) is None


def test_servings_unsaid():
    act = _rules("Tìm món canh chua cho bữa tối").before(_call("recipes.search", query="canh chua", servings=4))
    assert act.call["arguments"] == {"query": "canh chua"}
    assert _rules("Món canh chua cho năm người ăn").before(_call("recipes.search", query="canh chua", servings=5)) is None
    assert _rules("Món canh chua cho cả nhà").before(_call("recipes.search", query="canh chua", servings=4)) is None


def test_near_seq():
    act = _rules("Tìm quán phở quanh hồ Gươm", SEQ).before(_call("maps.search_place", query="phở", near="Hồ Gươm"))
    assert act.call["arguments"] == {"query": "phở"}
    assert _rules("Tìm quán phở quanh hồ Gươm").before(_call("maps.search_place", query="phở", near="Hồ Gươm")) is None


def test_meeting_contacts():
    r = _rules("Mai tớ họp online với chị Lệ Hằng lúc mấy giờ nhỉ")
    act = r.before(_call("video_meeting.list_meetings"))
    assert act.kind == "insert" and act.call == _call("contacts.search")
    r.record(act.call, {"ok": True, "contacts": []})
    assert r.before(_call("video_meeting.list_meetings")) is None
    assert _rules("Cho anh vô cuộc họp tám giờ").before(_call("video_meeting.list_meetings")) is None
    assert _rules("Mai tớ họp online với chị Lệ Hằng", SEQ).before(_call("video_meeting.list_meetings")) is None
    listed = [{"role": "user", "text": "Có họp gì không?"},
              {"role": "assistant", "text": "Dạ.", "tool_calls": [_call("video_meeting.list_meetings")],
               "tool_results": [{"ok": True, "meetings": [{"id": "mt_5"}]}]}]
    join = _call("video_meeting.join", meeting_id="mt_5")
    assert _rules("Vô cuộc họp với Lệ Hằng giùm anh", history=listed).before(join) is None  # meeting already listed


def test_bus_not_train():
    call = _call("train_bus_tickets.search", origin="Huế", destination="Vinh", date="2026-12-09", type="train")
    act = _rules("Chuyến xe sớm nhất đi Vinh mai").before(call)
    assert act.call["arguments"]["type"] == "bus"
    assert _rules("Chuyến tàu sớm nhất đi Vinh mai").before(call) is None
    assert _rules("Đi Vinh mai bằng xe máy hay gì đó").before(call) is None


def test_flight_code():
    act = _rules("Đặt hai vé đi Quy Nhơn ngày mười").before(
        _call("flights.search", origin="HAN", destination="QNX", date="2026-12-10"))
    assert act.call["arguments"] == {"origin": "HAN", "destination": "UIH", "date": "2026-12-10"}
    ok = _call("flights.search", origin="HAN", destination="UIH", date="2026-12-10")
    assert _rules("Đặt hai vé đi Quy Nhơn ngày mười").before(ok) is None
    # two cities said besides the origin: no guess
    assert _rules("Đi Quy Nhơn hay Nha Trang cũng được").before(
        _call("flights.search", origin="HAN", destination="QNX", date="2026-12-10")) is None


# --- round 32: near misses the round-30 rules used to get wrong --------------------------------------------------------
def test_day_filter_two_weekdays_is_a_choice():
    today = date(2026, 12, 8)  # Tuesday

    def day(text):
        return one_named_day(text, today, days_of_month, resolve_day)
    assert day("chủ nhật này hay chủ nhật sau mới có đám cưới") is None
    assert day("thứ tư hoặc thứ năm em rảnh hơn") is None
    assert day("sáng mai hay chiều mai cũng được") == date(2026, 12, 9)  # one day, two parts of it


def test_servings_kept_when_people_are_counted_another_way():
    call = _call("recipes.search", query="bún bò", servings=2)
    for text in ("Nấu bún bò cho hai vợ chồng", "Bún bò cho ba mẹ con ăn tối", "Nấu bún bò cho hai đứa nhỏ",
                 "Làm bún bò đãi 6 khách", "Nấu bún bò cho bốn thôi", "Bún bò đủ cho năm, nhé"):
        assert _rules(text).before(call) is None, text
    assert _rules("Nấu bún bò thật ngon").before(call).call["arguments"] == {"query": "bún bò"}
    assert _rules("Nấu bún bò cho bé ăn dặm").before(call) is not None  # no count said


def test_bus_not_train_leaves_trains_and_rides_to_the_station():
    call = _call("train_bus_tickets.search", origin="Huế", destination="Vinh", date="2026-12-09", type="train")
    for text in ("Vé xe lửa đi Vinh sáng mai", "Mua vé đường sắt đi Vinh", "Đặt vé đi Vinh rồi gọi xe ra bến giúp mình",
                 "Mua vé đi Vinh, nhớ bắt xe tới bến sớm"):
        assert _rules(text).before(call) is None, text
    assert _rules("Đặt vé xe giường nằm đi Vinh").before(call).call["arguments"]["type"] == "bus"


def test_meeting_contacts_not_for_groups_family_or_apps():
    meetings = _call("video_meeting.list_meetings")
    for text in ("Mai họp với Ban điều hành lúc mấy giờ", "Chiều nay họp với Phòng Nhân sự lúc nào",
                 "Tối nay gọi video với Mẹ lúc mấy giờ", "Mai họp với Zoom bên kia mấy giờ",
                 "Mai họp với Nhóm Sao Mai lúc nào"):
        assert _rules(text).before(meetings) is None, text
    assert _rules("Mai họp với chị Ba lúc mấy giờ").before(meetings).kind == "insert"  # a title keeps the name
    assert _rules("Mai gặp anh Khôi Nguyên lúc mấy giờ").before(meetings) is None  # no "với": as before
    assert _rules("Mai họp với Khôi Nguyên lúc mấy giờ").before(meetings).kind == "insert"
