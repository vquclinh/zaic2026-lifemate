"""Round 21: symbol_first (the portfolio before a made-up stock symbol), draft_no_send (no email.send when a draft was
asked) and twelve_twin (no second create 12 hours from the first when one clock time was said). Invented data."""
from lifemate.agent.rules import Rules, one_clock
from lifemate.io.catalog import Catalog


def _tool(name, kind, required=()):
    props = {k: {"type": "string"} for k in required}
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": list(required), "properties": props}}


CAT = Catalog({"apps": [
    {"id": "stocks", "name_vi": "Chứng khoán", "tools": [_tool("stocks.get_quote", "read", ["symbol"]),
                                                         _tool("stocks.get_portfolio", "read"),
                                                         _tool("stocks.place_order", "write", ["symbol"])]},
    {"id": "email", "name_vi": "Thư", "tools": [_tool("email.create_draft", "write"), _tool("email.send", "write")]},
    {"id": "alarm", "name_vi": "Báo thức", "tools": [_tool("alarm.create", "write", ["time"])]},
    {"id": "ride", "name_vi": "Gọi xe", "tools": [_tool("ride.book", "write", ["pickup", "dropoff", "vehicle"])]},
]})
SAMPLE = {"id": "r1", "context": {"current_time": "2026-10-01T09:00:00+07:00"}, "history": []}
PORTFOLIO = {"ok": True, "holdings": [{"symbol": "ZSM", "name": "CTCP Sao Mai", "quantity": 100}]}
QUOTE = {"name": "stocks.get_quote", "arguments": {"symbol": "SMA"}}


def test_symbol_first_reads_the_portfolio_before_a_made_up_symbol():
    r = Rules(CAT, SAMPLE, "Cổ phiếu Sao Mai giờ bao nhiêu em?", ["symbol_first"])
    act = r.before(QUOTE)
    assert act.kind == "insert" and act.call == {"name": "stocks.get_portfolio", "arguments": {}}


def test_symbol_first_leaves_said_seen_or_listed_symbols_alone():
    assert Rules(CAT, SAMPLE, "Giá mã SMA hôm nay sao em?", ["symbol_first"]).before(QUOTE) is None  # said
    r = Rules(CAT, SAMPLE, "Cổ phiếu Sao Mai giờ bao nhiêu em?", ["symbol_first"])
    r.record({"name": "stocks.get_portfolio", "arguments": {}}, PORTFOLIO)
    assert r.before(QUOTE) is None                                     # the portfolio was read in this turn
    r = Rules(CAT, SAMPLE, "Cổ phiếu Sao Mai giờ bao nhiêu em?", ["symbol_first"])
    r.record({"name": "notes.list", "arguments": {}}, {"ok": True, "notes": [{"content": "theo dõi mã SMA"}]})
    assert r.before(QUOTE) is None                                     # a result shows the symbol
    assert Rules(CAT, SAMPLE, "Cổ phiếu Sao Mai giờ bao nhiêu em?", []).before(QUOTE) is None


SEND = {"name": "email.send", "arguments": {"to": ["an@example.test"], "subject": "Lịch", "body": "Đã đổi lịch."}}


def test_draft_no_send_blocks_a_send_once_when_a_draft_was_asked():
    r = Rules(CAT, SAMPLE, "Soạn giúp chị một email nháp báo đổi lịch, chị đọc lại rồi mới gửi.", ["draft_no_send"])
    act = r.before(SEND)
    assert act.kind == "block" and "draft" in act.feedback
    assert r.before(SEND) is None                                      # once


def test_draft_no_send_keeps_an_asked_send():
    for text in ("Soạn email báo đổi lịch rồi gửi luôn cho anh An nhé.",
                 "Khỏi nháp, gửi thẳng email báo đổi lịch cho anh An.",
                 "Viết nháp xong gửi ngay cho anh An giúp chị."):
        assert Rules(CAT, SAMPLE, text, ["draft_no_send"]).before(SEND) is None, text


def _alarm(t):
    return {"name": "alarm.create", "arguments": {"time": t}}


def test_twelve_twin_blocks_the_evening_copy_of_one_spoken_time():
    r = Rules(CAT, SAMPLE, "Đặt báo thức chín giờ sáng tối mai nhé.", ["twelve_twin"])
    r.record(_alarm("2026-10-02T09:00:00+07:00"), {"ok": True, "id": "alm_01"})
    act = r.before(_alarm("2026-10-02T21:00:00+07:00"))
    assert act.kind == "block"
    assert r.before(_alarm("2026-10-02T06:00:00+07:00")) is None       # another hour


def test_twelve_twin_keeps_two_asked_times():
    for text in ("Nhắc uống thuốc tám giờ sáng và tám giờ tối nha.", "Nhắc uống thuốc lúc tám giờ sáng và tối.",
                 "Đặt báo thức mỗi ngày hai lần, tám giờ."):
        r = Rules(CAT, SAMPLE, text, ["twelve_twin"])
        r.record(_alarm("2026-10-02T08:00:00+07:00"), {"ok": True, "id": "alm_01"})
        assert r.before(_alarm("2026-10-02T20:00:00+07:00")) is None, text
    r = Rules(CAT, SAMPLE, "Đặt báo thức chín giờ sáng mai.", ["twelve_twin"])
    r.record(_alarm("2026-10-02T09:00:00+07:00"), {"ok": True, "done": False, "message": "lỗi"})
    assert r.before(_alarm("2026-10-02T21:00:00+07:00")) is None       # the first one was not made


def test_one_clock():
    assert one_clock("đặt báo thức 9 giờ sáng tối mai") and not one_clock("báo thức sáu giờ với sáu rưỡi")


def test_symbol_first_then_runs_the_wanted_read_with_the_named_holding():
    r = Rules(CAT, SAMPLE, "Cổ phiếu Sao Mai giờ bao nhiêu em?", ["symbol_first"])
    act = r.before(QUOTE)
    r.record(act.call, PORTFOLIO)
    follow = r.after(act.call, PORTFOLIO)
    assert follow.kind == "insert" and follow.call == {"name": "stocks.get_quote", "arguments": {"symbol": "ZSM"}}
    assert r.after(act.call, PORTFOLIO) is None                        # once
    r = Rules(CAT, SAMPLE, "Mã đấy giờ bao nhiêu em?", ["symbol_first"])  # no holding named: the model decides
    act = r.before(QUOTE)
    r.record(act.call, PORTFOLIO)
    assert r.after(act.call, PORTFOLIO) is None


BOOK = {"name": "ride.book", "arguments": {"pickup": "nhà", "dropoff": "ga Hà Nội", "vehicle": "car4"}}


def test_vehicle_ask_asks_when_no_vehicle_is_named():
    r = Rules(CAT, SAMPLE, "Gọi giúp anh cái xe từ nhà ra ga Hà Nội nhé.", ["vehicle_ask"])
    act = r.before(BOOK)
    assert act.kind == "replace"
    assert act.call == {"name": "sys.ask_missing_info", "arguments": {"tool_name": "ride.book", "params": ["vehicle"]}}
    assert r.before(BOOK) is None                                      # once


def test_vehicle_ask_keeps_a_named_or_known_vehicle():
    for text in ("Gọi xe bốn chỗ ra ga Hà Nội.", "Đặt xe máy ra ga giúp em.", "Book taxi ra ga nhé."):
        assert Rules(CAT, SAMPLE, text, ["vehicle_ask"]).before(BOOK) is None, text
    r = Rules(CAT, SAMPLE, "Đặt lại chuyến đó ra ga Hà Nội nhé.", ["vehicle_ask"])
    r.record({"name": "ride.list", "arguments": {}}, {"ok": True, "rides": [{"id": "ride_1", "vehicle": "car7"}]})
    assert r.before(BOOK) is None                                      # a result names the vehicle
