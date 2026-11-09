"""Round 18: weather_pick (a weather condition whose two branches both ask for something) and the "cứ để ..." empty
branch of weather_branch. Invented data."""
from lifemate.agent.rules import Rules, empty_weather_branch, weather_branches, weather_tools
from lifemate.agent.threshold import amounts_in
from lifemate.io.catalog import Catalog


def _tool(name, kind):
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": [], "properties": {}}}


CAT = Catalog({"apps": [
    {"id": "weather", "name_vi": "Thời tiết", "tools": [_tool("weather.get_forecast", "read"),
                                                       _tool("weather.get_current", "read")]},
    {"id": "robot_vacuum", "name_vi": "Robot", "tools": [_tool("robot_vacuum.start", "write")]},
    {"id": "loyalty", "name_vi": "Điểm", "tools": [_tool("loyalty.get_points", "read"),
                                                   _tool("loyalty.redeem", "write")]},
    {"id": "calendar", "name_vi": "Lịch", "tools": [_tool("calendar.list_events", "read"),
                                                    _tool("calendar.cancel_event", "write")]},
    {"id": "ride_hailing", "name_vi": "Xe", "tools": [_tool("ride_hailing.book", "write")]},
    {"id": "ewallet", "name_vi": "Ví", "tools": [_tool("ewallet.transfer", "write")]},
]})
SAMPLE = {"id": "w1", "context": {"current_time": "2026-10-01T09:00:00+07:00"}, "history": []}
RAIN = {"ok": True, "forecast": [{"location": "Huế", "date": "2026-10-02", "condition": "mưa", "rain": True}]}
DRY = {"ok": True, "forecast": [{"location": "Huế", "date": "2026-10-02", "condition": "nắng", "rain": False}]}


def _rules(text, weather, enabled=("weather_pick",)):
    r = Rules(CAT, SAMPLE, text, list(enabled))
    r.record({"name": "weather.get_forecast", "arguments": {"date": "2026-10-02"}}, weather)
    return r


def test_branches_and_tools():
    b = weather_branches("Mai mưa thì cho robot hút bụi phòng khách, còn không mưa thì đổi điểm lấy voucher cà phê nha.")
    assert b == {"rain": "cho robot hút bụi phòng khách", "dry": "đổi điểm lấy voucher cà phê nha"}
    assert "robot_vacuum.start" in weather_tools(b["rain"]) and "loyalty.redeem" in weather_tools(b["dry"])
    assert weather_branches("Mai mưa thì huỷ buổi chạy bộ, không mưa thì thôi.") is None   # one branch is empty
    assert weather_branches("Nếu lạnh dưới mười độ hay mưa thì bật máy sưởi, không thì tắt.") is None


def test_other_branch_write_is_blocked_once():
    text = "Mai mưa thì cho robot hút bụi phòng khách, còn không mưa thì đổi điểm lấy voucher cà phê nha."
    r = _rules(text, RAIN)
    act = r.before({"name": "loyalty.redeem", "arguments": {"reward_id": "rw_02"}})
    assert act.kind == "block" and act.rule == "weather_pick" and "robot" in act.feedback
    assert r.before({"name": "loyalty.redeem", "arguments": {"reward_id": "rw_02"}}) is None   # only once
    r = _rules(text, RAIN)
    assert r.before({"name": "robot_vacuum.start", "arguments": {}}) is None                 # the right branch
    r = _rules(text, DRY)
    assert r.before({"name": "robot_vacuum.start", "arguments": {}}).kind == "block"
    assert r.before({"name": "loyalty.redeem", "arguments": {}}) is None


def test_amount_of_the_other_branch_is_blocked():
    text = "Chiều nay mưa thì chuyển chị Hoa bốn trăm năm chục nghìn đi xe, không thì hai trăm nghìn thôi."
    assert amounts_in(text) == {450000.0, 200000.0}
    r = _rules(text, RAIN)
    assert r.before({"name": "ewallet.transfer", "arguments": {"contact_id": "c_02", "amount": 200000}}).kind == "block"
    r = _rules(text, RAIN)
    assert r.before({"name": "ewallet.transfer", "arguments": {"contact_id": "c_02", "amount": 450000}}) is None


def test_left_alone():
    text = "Mai mưa thì huỷ lịch đi dạo rồi nhắn Bình, còn không mưa thì đặt ô tô bốn chỗ ra công viên."
    r = Rules(CAT, SAMPLE, text, ["weather_pick"])
    assert r.before({"name": "calendar.cancel_event", "arguments": {}}) is None   # no weather read yet
    r = _rules(text, RAIN, enabled=())
    assert r.before({"name": "ride_hailing.book", "arguments": {}}) is None       # switched off
    r = _rules(text, RAIN)
    assert r.before({"name": "calendar.list_events", "arguments": {}}) is None    # reads are never blocked
    assert r.before({"name": "ride_hailing.book", "arguments": {}}).kind == "block"


def test_keep_as_is_branch():
    assert empty_weather_branch("Mai có mưa thì huỷ trận cầu lông đi, còn không mưa thì cứ để lịch đó.") == "dry"
    assert empty_weather_branch("Mai mưa thì cứ để đèn sân, không mưa thì tắt đèn sân đi.") == "rain"
