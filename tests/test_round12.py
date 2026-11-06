"""Round 12, hard-coded rule families (lifemate/agent/rules.py): many spoken forms per family, each rule through the
`Rules` hook with a small catalog, and the agent loop with rules on."""
import json
from datetime import date, datetime

import pytest
from conftest import needs_data

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.plan import plan_text
from lifemate.agent.rules import (NEXT_MONTH, RULE_NAMES, THIS_MONTH, Rules, days_of_month, empty_weather_branch,
                                  parse_clock, parse_rule_names, producers, rained, resolve_day, span_minutes,
                                  superlative_tie, unique_full_match, weekdays, words_to_int)
from lifemate.guard import Guard, GuardConfig
from lifemate.io.catalog import ASK_TOOL, Catalog
from lifemate.llm.base import ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder


# =====================================================================================================================
# numbers and clock times
# =====================================================================================================================
@pytest.mark.parametrize("text, value", [
    ("0", 0), ("7", 7), ("12", 12), ("một", 1), ("tư", 4), ("bốn", 4), ("năm", 5), ("lăm", 5), ("mười", 10),
    ("mười một", 11), ("mười lăm", 15), ("mười chín", 19), ("hai mươi", 20), ("hai chục", 20), ("hai mốt", 21),
    ("hai mươi mốt", 21), ("hai lăm", 25), ("ba mươi", 30), ("ba chục", 30), ("bốn lăm", 45),
    ("năm mươi lăm", 55), ("chín mươi chín", 99),
])
def test_words_to_int(text, value):
    assert words_to_int(text) == value


@pytest.mark.parametrize("text", ["", "mười mười", "bảy người", "hai ba bốn"])
def test_words_to_int_rejects(text):
    assert words_to_int(text) is None


@pytest.mark.parametrize("text, hm", [
    ("bảy rưỡi", (7, 30, "")), ("bảy giờ rưỡi", (7, 30, "")), ("tám giờ", (8, 0, "")), ("tám giờ mười", (8, 10, "")),
    ("tám giờ mười phút", (8, 10, "")), ("mười giờ hai mươi", (10, 20, "")), ("mười giờ kém mười lăm", (9, 45, "")),
    ("chín giờ kém năm", (8, 55, "")), ("hai giờ chiều", (2, 0, "chiều")), ("ba giờ mười lăm chiều", (3, 15, "chiều")),
    ("sáu rưỡi sáng", (6, 30, "sáng")), ("19:30", (19, 30, "")), ("7h30", (7, 30, "")), ("7 giờ 30", (7, 30, "")),
    ("mười một giờ đêm", (11, 0, "đêm")),
])
def test_parse_clock(text, hm):
    assert parse_clock(text) == hm


@pytest.mark.parametrize("text", ["bảy người", "ba cây số", "nhà", "năm lít"])
def test_parse_clock_rejects(text):
    assert parse_clock(text) is None


# =====================================================================================================================
# spans "từ ... đến/tới ..." -> minutes
# =====================================================================================================================
@pytest.mark.parametrize("text, now, minutes", [
    ("Tối nay anh tập đàn từ bảy rưỡi tới tám giờ mười, ghi vô tiến độ giúp anh.", (20, 50), 40),
    ("Chị đọc sách từ ba giờ, à không, ba rưỡi đến giờ, ghi giúp chị.", (16, 5), 35),
    ("Em luyện nghe từ tám giờ, à nhầm, tám rưỡi đến chín giờ hai mươi, cộng vào giúp em.", (9, 25), 50),
    ("Anh vừa học từ một rưỡi đến hai giờ mười lăm chiều, ghi lại giúp anh.", (14, 55), 45),
    ("Tối qua em ôn bài từ tám giờ tới chín giờ kém mười lăm, ghi giùm em.", (6, 55), 45),
    ("Anh tập từ sáu giờ sáng tới sáu giờ bốn lăm, ghi buổi tập giúp anh.", (9, 0), 45),
    ("Em chạy từ 5 giờ 30 đến 6 giờ 10 sáng nay.", (9, 0), 40),
    ("Học từ tám giờ tới bây giờ, ghi giúp tớ.", (9, 20), 80),
])
def test_span_minutes(text, now, minutes):
    assert span_minutes(text, datetime(2026, 10, 2, *now)) == minutes


@pytest.mark.parametrize("text", [
    "Sáng nay tôi đi bộ từ nhà ra công viên, đi mất nhiêu phút thì ghi bấy nhiêu.",
    "Ghi giùm anh ba mươi phút học tiếng Pháp tối nay.",
    "Học từ bảy giờ tới tám giờ, rồi từ chín giờ tới mười giờ.",  # two spans: not one value
])
def test_span_minutes_none(text):
    assert span_minutes(text, datetime(2026, 10, 2, 21, 0)) is None


# =====================================================================================================================
# dates: day of month, weekdays
# =====================================================================================================================
@pytest.mark.parametrize("text, found", [
    ("nhắc em kiểm tra máy hôm hai mốt tháng này nha", {(21, THIS_MONTH)}),
    ("dời buổi gặp sang ngày mười bảy tháng mười", {(17, 10)}),
    ("trực ca tám giờ sáng hôm hai tư nhé", {(24, None)}),
    ("họp mùng năm tháng sau", {(5, NEXT_MONTH)}),
    ("khai giảng mồng hai tháng mười một", {(2, 11)}),
    ("bữa mười lăm tới anh về", {(15, None)}),
    ("hôm 28 em nhắc anh", {(28, None)}),
])
def test_days_of_month(text, found):
    assert days_of_month(text) == found


@pytest.mark.parametrize("text", [
    "gọi thợ qua sửa hôm trước ngày dọn nhà",  # relative to another date
    "chuyển ba ngày nữa", "ngày hai lần", "hôm nay trời đẹp", "giao hàng sau ngày mười",
])
def test_days_of_month_none(text):
    assert days_of_month(text) == set()


def test_resolve_day():
    today = date(2026, 10, 1)
    assert resolve_day(21, THIS_MONTH, today) == date(2026, 10, 21)
    assert resolve_day(5, NEXT_MONTH, today) == date(2026, 11, 5)
    assert resolve_day(17, 10, today) == date(2026, 10, 17)
    assert resolve_day(2, 1, today) == date(2027, 1, 2)  # a month already passed this year: next year
    assert resolve_day(3, None, date(2026, 10, 20)) == date(2026, 11, 3)  # the first such day from today on
    assert resolve_day(31, NEXT_MONTH, date(2026, 10, 1)) is None  # 31 November does not exist


@pytest.mark.parametrize("text, days", [
    ("cuộc họp lúc mười giờ thứ năm", {3}), ("thứ hai tuần sau", {0}), ("chủ nhật này", {6}),
    ("thứ tư hoặc thứ sáu", {2, 4}), ("về đích thứ năm lần này", set()), ("hôm nay", set()),
])
def test_weekdays(text, days):
    assert weekdays(text) == days


# =====================================================================================================================
# weather conditions with an empty branch
# =====================================================================================================================
@pytest.mark.parametrize("text, empty", [
    ("Nếu mai mưa thì hoãn buổi tập muộn một tiếng, không mưa giữ nguyên.", "dry"),
    ("Nếu mai mưa thì hoãn buổi tập muộn một tiếng, không mưa rữa nguyên.", "dry"),  # "giữ" misheard
    ("Sáng mai mà mưa thì đổi giờ tưới cây sang tám giờ, còn không mưa thì cứ để nguyên bảy giờ nhé.", "dry"),
    ("Nếu mai mưa thì dời buổi chạy muộn hai tiếng, nhắn cho Hoa giờ mới, không mưa thì thôi.", "dry"),
    ("Nếu mai mưa thì huỷ lịch dã ngoại giúp tôi nhé.", "dry"),
    ("Em xem thứ bảy có mưa thì huỷ buổi câu cá cho tôi.", "dry"),
    ("Xem giúp mai có mưa không, mưa thì huỷ buổi đá cầu, còn không mưa thì cứ để nguyên nha.", "dry"),
    ("Mai mà hổng mưa thì huỷ chuyến taxi bảy giờ, tôi tự đạp xe, không thì thôi nghe.", "rain"),
    ("Thứ sáu này nắng thì hẹn thợ sơn tới nha, mưa thì thôi.", "rain"),
    ("Mai mà trời không mưa thì em xếp lịch đạp xe cho chị lúc năm giờ sáng nha.", "rain"),
    ("Em coi ngoài vườn giờ sao, không mưa thì nhắn anh Tâm cứ cho người qua cắt cỏ chiều nay.", "rain"),
])
def test_empty_weather_branch(text, empty):
    assert empty_weather_branch(text) == empty


@pytest.mark.parametrize("text", [
    "Mai mưa thì huỷ buổi gặp rồi nhắn cô Hạ, còn không mưa thì đặt xe bảy chỗ từ nhà tới đó.",
    "Chiều nay mưa thì cho robot lau nhà, không mưa thì nhắc tôi tưới cây nha.",
    "Mai không mưa thì giữ cho anh hai cuốn sách đó, mưa thì giữ một cuốn thôi.",
    "Nếu đang mưa hay lạnh dưới mười lăm độ thì bật máy sưởi nhé.",
    "Em xem ngoài trời có dưới hai mươi độ không, lạnh thì bật máy sưởi.",
    "Chỗ anh đang mưa thì chuyển chị Hoa năm trăm nghìn, không thì hai trăm nghìn thôi em.",
    "Bật đèn phòng khách giúp anh.",
])
def test_empty_weather_branch_none(text):
    assert empty_weather_branch(text) is None


def test_rained():
    assert rained({"ok": True, "forecast": [{"date": "2026-01-01", "condition": "có mây", "rain": False}]}) is False
    assert rained({"ok": True, "forecast": [{"condition": "mưa rào", "rain": True}]}) is True
    assert rained({"ok": True, "current": [{"temperature_c": 30, "condition": "mưa rào"}]}) is True
    assert rained({"ok": True, "current": [{"temperature_c": 27, "condition": "nắng"}]}) is False
    assert rained({"ok": False, "error": "x"}) is None and rained({"ok": True}) is None


# =====================================================================================================================
# superlatives and unique matches over listed items
# =====================================================================================================================
BIKES = [
    {"id": "b1", "name": "Xe đạp thường 1", "station": "Trạm Hồ Sen", "available": True, "price_per_hour": 9000},
    {"id": "b2", "name": "Xe đạp điện 2", "station": "Trạm Hồ Sen", "available": True, "price_per_hour": 20000},
    {"id": "b3", "name": "Xe đạp gấp 3", "station": "Trạm Hồ Sen", "available": True, "price_per_hour": 9000},
    {"id": "b4", "name": "Xe đạp thường 4", "station": "Trạm Hồ Sen", "available": False, "price_per_hour": 7000},
    {"id": "b5", "name": "Xe đạp thường 5", "station": "Trạm Cầu Gỗ", "available": True, "price_per_hour": 4000},
]
FLIGHTS = [
    {"id": "f1", "date": "2027-01-10", "depart": "06:00", "arrive": "08:00", "airline": "Sao Mai Air", "price": 1700000},
    {"id": "f2", "date": "2027-01-10", "depart": "09:00", "arrive": "11:00", "airline": "Cánh Diều", "price": 1200000},
    {"id": "f3", "date": "2027-01-10", "depart": "19:00", "arrive": "21:00", "airline": "Cánh Diều", "price": 900000},
]


@pytest.mark.parametrize("text, chosen, tied", [
    ("giữ giúp tôi chiếc rẻ nhất ở trạm Hồ Sen nghen", "b1", ["b1", "b3"]),  # b4 is taken, b5 elsewhere
    ("Giữ giùm tôi chiếc rẻ nhứt ở trạm Hồ Sen nghe em", "b3", ["b1", "b3"]),
    ("giữ chiếc thường rẻ nhất ở Hồ Sen", "b1", None),  # "thường" singles out b1
    ("giữ chiếc mắc nhất ở Hồ Sen", "b2", None),  # one most expensive
    ("đặt chuyến sớm nhất", "f1", None),  # the time decides, not the shared date
    ("đặt chuyến rẻ nhất", "f3", None),
    ("đặt chuyến Cánh Diều buổi sáng", "f2", None),  # no superlative
])
def test_superlative_tie(text, chosen, tied):
    items = BIKES if chosen.startswith("b") else FLIGHTS
    pick = next(x for x in items if x["id"] == chosen)
    got = superlative_tie(text, pick, items)
    assert (None if got is None else [x["id"] for x in got]) == tied


CONTACTS = [{"id": "c1", "name": "Mẹ", "phone": "0901"}, {"id": "c2", "name": "Chú Tư", "phone": "0902"},
            {"id": "c3", "name": "Nhung", "phone": "0903"}]
TRACKS = [{"id": "t1", "title": "Gió mùa", "artist": "Quang Vinh"},
          {"id": "t2", "title": "Phố cũ", "artist": "Minh Khang"},
          {"id": "t3", "title": "Bến xưa", "artist": "Minh Khang"}]


@pytest.mark.parametrize("items, text, hit", [
    (CONTACTS, "Gọi giùm tôi Mẹ nha.", "c1"),
    (CONTACTS, "Nhắn cho Nhung là chiều nay gặp nhé.", "c3"),
    (TRACKS, "Con ơi, nghe chán rồi, mở bài mô của Quang Vinh cho cô nghe.", "t1"),
    (TRACKS, "mở bài Phố cũ", "t2"),
    (TRACKS, "mở một bài của Minh Khang", None),  # two tracks of Minh Khang
    (CONTACTS, "gọi cho cô giáo", None),
    (BIKES, "giữ một xe đạp thường", None),  # generic words only
])
def test_unique_full_match(items, text, hit):
    got = unique_full_match(items, text)
    assert (None if got is None else got["id"]) == hit


# =====================================================================================================================
# the Rules hook on a small catalog
# =====================================================================================================================
def _tool(name, kind, props=None, required=(), returns=""):
    return {"name": name, "kind": kind, "returns": returns,
            "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}


CAT = Catalog({"apps": [
    {"id": "robot_vacuum", "tools": [
        _tool("robot_vacuum.get_status", "read", returns="battery, status, mode, rooms[], current_job"),
        _tool("robot_vacuum.start", "write", {"rooms": {"type": "array"}, "mode": {"type": "string"}}),
        _tool("robot_vacuum.stop", "write")]},
    {"id": "contacts", "tools": [
        _tool("contacts.search", "read", {"query": {"type": "string"}}, returns="contacts[]: id, name, phone")]},
    {"id": "phone", "tools": [
        _tool("phone.call", "write", {"contact_id": {"type": "string", "x-ref": "contacts.contacts"},
                                      "phone_number": {"type": "string"}})]},
    {"id": "bike_rental", "tools": [
        _tool("bike_rental.find_bikes", "read", {"near": {"type": "string"}}, returns="bikes[]: id, name, price"),
        _tool("bike_rental.reserve", "write", {"bike_id": {"type": "string", "x-ref": "bike_rental.bikes"}},
              required=["bike_id"])]},
    {"id": "weather", "tools": [_tool("weather.get_forecast", "read", {"date": {"type": "string"}})]},
    {"id": "alarm", "tools": [
        _tool("alarm.list", "read", returns="alarms[]: id, time, label"),
        _tool("alarm.update", "write", {"alarm_id": {"type": "string", "x-ref": "alarm.alarms"},
                                        "time": {"type": "string"}}, required=["alarm_id"])]},
    {"id": "learning", "tools": [
        _tool("learning.list_courses", "read", returns="courses[]: id, title"),
        _tool("learning.log_progress", "write", {"course_id": {"type": "string", "x-ref": "learning.courses"},
                                                 "minutes": {"type": "integer"}}, required=["course_id", "minutes"])]},
    {"id": "tasks", "tools": [
        _tool("tasks.add", "write", {"title": {"type": "string"}, "due": {"type": "string"}}, required=["title"])]},
    {"id": "sys", "tools": [_tool(ASK_TOOL, "meta", {"tool_name": {"type": "string"}, "params": {"type": "array"}})]},
]})


def _sample(history=(), now="2026-10-01T09:00:00+07:00"):
    return {"id": "x", "context": {"current_time": now}, "history": list(history)}


def _hist(calls_results):
    return [{"role": "user", "audio_text": "..."},
            {"role": "assistant", "text": "...", "tool_calls": [c for c, _ in calls_results],
             "tool_results": [r for _, r in calls_results]}]


def C(name, **arguments):
    return {"name": name, "arguments": arguments}


def test_rule_names():
    assert parse_rule_names("all") == list(RULE_NAMES)
    assert parse_rule_names("produce,no_reread") == ["produce", "no_reread"]
    with pytest.raises(ValueError):
        Rules(CAT, _sample(), "", ["no_such_rule"])


def test_producers_from_the_catalog():
    assert producers(CAT, "robot_vacuum.start") == ["robot_vacuum.get_status"]  # returns rooms / mode
    assert producers(CAT, "robot_vacuum.stop") == []
    assert producers(CAT, "learning.log_progress") == ["learning.list_courses"]  # returns the courses collection
    assert producers(CAT, "bike_rental.reserve") == ["bike_rental.find_bikes"]  # no required parameter: called as {}
    assert producers(CAT, "phone.call") == []  # contacts is another app: never inserted for phone.call


def test_produce_inserts_the_read_once():
    r = Rules(CAT, _sample(), "cho robot dọn phòng khách", ["produce"])
    start = C("robot_vacuum.start", rooms=["phòng khách"])
    act = r.before(start)
    assert act.kind == "insert" and act.call == C("robot_vacuum.get_status")
    r.record(act.call, {"ok": True, "rooms": ["phòng khách"]})
    assert r.before(start) is None  # the model proposes the write again: it runs
    assert r.before(C("robot_vacuum.stop")) is None  # no producer for stop


def test_produce_before_an_ask_and_not_when_known():
    r = Rules(CAT, _sample(), "ghi tiến độ khoá học", ["produce"])
    act = r.before(C(ASK_TOOL, tool_name="learning.log_progress", params=["course_id"]))
    assert act.kind == "insert" and act.call["name"] == "learning.list_courses"
    hist = _hist([(C("learning.list_courses"), {"ok": True, "courses": [{"id": "course_1", "title": "Nhật"}]})])
    r = Rules(CAT, _sample(hist), "ghi tiến độ", ["produce"])
    assert r.before(C("learning.log_progress", course_id="course_1", minutes=30)) is None  # ID seen in history
    r = Rules(CAT, _sample(), "ghi tiến độ", ["produce"])
    act = r.before(C("learning.log_progress", course_id="course_9", minutes=30))  # an ID nobody has shown
    assert act.kind == "insert"


def test_no_reread_blocks_once():
    hist = _hist([(C("contacts.search", query="Chú Tư"), {"ok": True, "contacts": [{"id": "c2", "name": "Chú Tư"}]})])
    r = Rules(CAT, _sample(hist), "nhắn chú Tư", ["no_reread"])
    again = C("contacts.search", query="Chú Tư")
    act = r.before(again)
    assert act.kind == "block" and "earlier turn" in act.feedback
    assert r.before(again) is None  # insisted: let through
    assert r.before(C("contacts.search", query="Nhung")) is None  # other arguments: a new read


def test_weather_branch_blocks_writes_after_the_weather():
    text = "Nếu mai mưa thì hoãn báo thức muộn nửa tiếng, không mưa giữ nguyên."
    r = Rules(CAT, _sample(), text, ["weather_branch"])
    update = C("alarm.update", alarm_id="a2", time="2026-10-02T07:00:00+07:00")
    assert r.before(update) is None  # no weather read yet
    r.record(C("weather.get_forecast", date="2026-10-02"), {"ok": True, "forecast": [{"rain": False}]})
    act = r.before(update)
    assert act.kind == "block" and "does not rain" in act.feedback
    assert r.before(C("alarm.list")) is None  # reads are not blocked
    r = Rules(CAT, _sample(), text, ["weather_branch"])
    r.record(C("weather.get_forecast", date="2026-10-02"), {"ok": True, "forecast": [{"rain": True}]})
    assert r.before(update) is None  # it rains: the branch with an action


def test_superlative_tie_asks():
    hist = _hist([(C("bike_rental.find_bikes", near="Hồ Sen"), {"ok": True, "bikes": BIKES})])
    r = Rules(CAT, _sample(hist), "giữ giúp tôi chiếc rẻ nhất ở trạm Hồ Sen nghen", ["superlative_tie"])
    act = r.before(C("bike_rental.reserve", bike_id="b1"))
    assert act.kind == "replace" and act.call == C(ASK_TOOL, tool_name="bike_rental.reserve", params=["bike_id"])
    r = Rules(CAT, _sample(hist), "giữ chiếc điện rẻ nhất ở Hồ Sen", ["superlative_tie"])
    assert r.before(C("bike_rental.reserve", bike_id="b2")) is None


def test_unique_match_calls_instead_of_asking():
    r = Rules(CAT, _sample(), "Gọi giùm tôi Mẹ nha.", ["unique_match"])
    r.record(C("contacts.search", query="Mẹ"), {"ok": True, "contacts": [CONTACTS[0]]})
    act = r.before(C(ASK_TOOL, tool_name="phone.call", params=["contact_id"]))
    assert act.kind == "replace" and act.call == C("phone.call", contact_id="c1")
    r = Rules(CAT, _sample(), "gọi cho cô giáo", ["unique_match"])
    r.record(C("contacts.search", query="cô"), {"ok": True, "contacts": CONTACTS})
    assert r.before(C(ASK_TOOL, tool_name="phone.call", params=["contact_id"])) is None


def test_span_minutes_and_day_of_month_fix_arguments():
    r = Rules(CAT, _sample(now="2026-10-01T20:50:00+07:00"),
              "Tối nay anh tập đàn từ bảy rưỡi tới tám giờ mười, ghi vô tiến độ giúp anh.", ["span_minutes"])
    act = r.before(C("learning.log_progress", course_id="course_1", minutes=50))
    assert act.kind == "run" and act.call["arguments"]["minutes"] == 40 and act.note["changed"] == {"minutes": [50, 40]}
    assert r.before(C("learning.log_progress", course_id="course_1", minutes=40)) is None
    text = "thêm việc thay lõi lọc nước, hạn năm giờ chiều hôm hai mốt tháng này nha"
    r = Rules(CAT, _sample(now="2026-10-01T09:00:00+07:00"), text, ["day_of_month"])
    act = r.before(C("tasks.add", title="Thay lõi lọc nước", due="2026-10-03T17:00:00+07:00"))
    assert act.kind == "run" and act.call["arguments"]["due"] == "2026-10-21T17:00:00+07:00"
    assert r.before(C("tasks.add", title="x", due="2026-10-21T17:00:00+07:00")) is None
    r = Rules(CAT, _sample(now="2026-09-25T09:00:00+07:00"), "họp mười giờ sáng thứ ba hôm hai chín", ["day_of_month"])
    assert r.before(C("tasks.add", title="x", due="2026-09-28T10:00:00+07:00")).call["arguments"]["due"] \
        == "2026-09-29T10:00:00+07:00"  # 29/9/2026 is a Tuesday
    r = Rules(CAT, _sample(now="2026-09-25T09:00:00+07:00"), "họp thứ tư hôm hai chín", ["day_of_month"])
    assert r.before(C("tasks.add", title="x", due="2026-09-28T10:00:00+07:00")) is None  # weekday disagrees: left


def test_rules_off_change_nothing():
    r = Rules(CAT, _sample(), "Nếu mai mưa thì hoãn, không mưa giữ nguyên.", [])
    r.record(C("weather.get_forecast"), {"ok": True, "forecast": [{"rain": False}]})
    for call in (C("robot_vacuum.start"), C("alarm.update", alarm_id="a", time="2026-10-03T07:00:00+07:00"),
                 C(ASK_TOOL, tool_name="phone.call", params=["contact_id"])):
        assert r.before(call) is None


# =====================================================================================================================
# the agent loop with rules (real train data)
# =====================================================================================================================
def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


@needs_data
def test_loop_runs_the_inserted_read_and_records_it(train):
    split, catalog, zaic = train
    s = next(x for x in split.samples if "robot_vacuum" in x["context"]["installed_apps"] and not x.get("history"))
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    conv = PromptBuilder(catalog).build(s, {}, ["cho robot dọn nhà"])
    plan_llm = ScriptedLLM([plan_text("cho robot dọn nhà", "act", ["robot_vacuum.start"])])
    start, stop = _call("robot_vacuum.start"), _call("stop")
    llm = ScriptedLLM([start, start, stop])
    rules = Rules(catalog, s, "cho robot dọn nhà", ["produce"])
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(), plan=lambda m: plan_llm.candidates(m, None, 1), rules=rules)
    names = [c["name"] for c in trace.calls]
    assert names == ["robot_vacuum.get_status", "robot_vacuum.start"]
    assert [c["name"] for c in env.get_tool_calls()] == names  # every executed call is in the submission
    assert trace.steps[0]["rule"]["rule"] == "produce" and trace.steps[0]["rule"]["kind"] == "insert"
    shown = [m["content"] for m in conv.messages() if m["role"] == "assistant"]
    assert any("robot_vacuum.get_status" in t for t in shown)  # the conversation shows the read that was made


@needs_data
def test_loop_block_is_a_not_executed_message(train):
    split, catalog, zaic = train
    s = next(x for x in split.samples if any(c.get("name") == "alarm.list" and not c.get("arguments")
                                             for t in x.get("history") or [] for c in t.get("tool_calls") or []))
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex.from_history(s["history"]),
                  GuardConfig(check_repeat=False))
    conv = PromptBuilder(catalog).build(s, {}, ["mai có báo thức nào"])
    llm = ScriptedLLM([_call("alarm.list"), _call("stop")])
    rules = Rules(catalog, s, "mai có báo thức nào", ["no_reread"])
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(), rules=rules)
    assert trace.calls == [] and env.get_tool_calls() == [] and trace.stop_reason == "stop"
    assert trace.steps[0]["rule"] == {"rule": "no_reread", "kind": "block"}
    assert any("earlier turn" in str(m.get("content")) for m in conv.messages())
