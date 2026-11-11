"""Round 24 rules: note_list_first, note_tie_ask, arm_mode_ask, lottery_number_ask, package_tie_ask (asked last,
through ask_later), unit_dimension, and robot_stop_quiet on a condition about something else. Invented data."""
from lifemate.agent.rules import (
    Rules,
    note_key_words,
    robot_stop_only,
    said_units,
    unit_fix,
)
from lifemate.io.catalog import ASK_TOOL, Catalog


def _tool(name, kind, required=(), optional=()):
    props = {k: {"type": "string"} for k in (*required, *optional)}
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": list(required), "properties": props}}


CAT = Catalog({"apps": [
    {"id": "notes", "name_vi": "Ghi chú", "tools": [_tool("notes.list", "read"), _tool("notes.create", "write", ["title"]),
                                                    _tool("notes.append", "write", ["note_id", "content"])]},
    {"id": "home_security", "name_vi": "An ninh", "tools": [_tool("home_security.arm", "write", ["mode"]),
                                                           _tool("home_security.list_alerts", "read")]},
    {"id": "lottery", "name_vi": "Xổ số", "tools": [_tool("lottery.check_ticket", "read",
                                                         ["province", "date", "number"])]},
    {"id": "package_tracking", "name_vi": "Đơn hàng", "tools": [
        _tool("package_tracking.track", "read"),
        _tool("package_tracking.reschedule_delivery", "write", ["tracking_id", "time"])]},
    {"id": "calculator", "name_vi": "Máy tính", "tools": [_tool("calculator.convert_unit", "read",
                                                               ["value", "from_unit", "to_unit"])]},
]})
NOW = {"current_time": "2026-03-02T09:00:00+07:00"}
NOTES = {"ok": True, "notes": [{"id": "note_31", "title": "Cắm trại hè", "content": ""},
                               {"id": "note_32", "title": "Cắm trại Tết", "content": ""},
                               {"id": "note_33", "title": "Sổ chi tiêu", "content": ""},
                               {"id": "note_34", "title": "Du lịch Huế", "content": ""}]}
LIST = {"name": "notes.list", "arguments": {}}


def _sample(history=()):
    return {"id": "x", "context": NOW, "history": list(history)}


def _append(note_id):
    return {"name": "notes.append", "arguments": {"note_id": note_id, "content": "mang võng"}}


def _listed_turn(result):
    return [{"role": "user", "text": "Đọc các ghi chú của tôi."},
            {"role": "assistant", "text": "Dạ.", "tool_calls": [LIST], "tool_results": [result]}]


def test_note_key_words():
    assert note_key_words("Ghi vô ghi chú cắm trại là mang võng nha") == ["cắm", "trại", "mang"]
    assert note_key_words("thêm vô cái note vừa nãy nhé") == []
    assert note_key_words("đọc ghi chú A rồi ghi vào ghi chú B") == []  # two notes named: not ours to pick


def test_note_list_first_lists_once_before_an_append_by_name():
    r = Rules(CAT, _sample(), "Ghi vô ghi chú cắm trại là mang võng nha.", ["note_list_first"])
    act = r.before(_append("note_31"))
    assert act.kind == "insert" and act.call == LIST
    assert r.before(_append("note_31")) is None
    # a listing in the history, or a note only pointed at, needs no new listing
    assert Rules(CAT, _sample(_listed_turn(NOTES)), "Ghi vô ghi chú cắm trại là mang võng nha.",
                 ["note_list_first"]).before(_append("note_31")) is None
    assert Rules(CAT, _sample(), "Thêm cái đó vô note vừa nãy nhé.", ["note_list_first"]).before(_append("n")) is None


def test_note_tie_ask_turns_down_then_asks():
    r = Rules(CAT, _sample(_listed_turn(NOTES)), "Ghi vô ghi chú cắm trại là mang võng nha.", ["note_tie_ask"])
    first = r.before(_append("note_31"))
    assert first.kind == "block" and "note_id" in first.feedback and first.note["tied"] == ["note_31", "note_32"]
    again = r.before(_append("note_31"))
    assert again.kind == "replace" and again.call == {"name": ASK_TOOL, "arguments": {
        "tool_name": "notes.append", "params": ["note_id"]}}


def test_note_tie_ask_leaves_one_match_and_a_word_inside_a_title():
    for text in ("Ghi vô ghi chú cắm trại Tết là mang võng.", "Ghi vào ghi chú lịch là mai đi.",
                 "Ghi vô ghi chú sổ chi là năm chục."):
        r = Rules(CAT, _sample(_listed_turn(NOTES)), text, ["note_tie_ask"])
        assert r.before(_append("note_32")) is None, text


def test_ask_later_is_added_at_stop_unless_the_model_asked():
    r = Rules(CAT, _sample(_listed_turn(NOTES)), "Ghi vô ghi chú cắm trại là mang võng nha.", ["note_tie_ask"])
    assert r.before(_append("note_31")).kind == "block"
    act = r.at_stop()
    assert act.kind == "insert" and act.call["name"] == ASK_TOOL and act.call["arguments"]["params"] == ["note_id"]
    assert r.at_stop() is None
    r = Rules(CAT, _sample(_listed_turn(NOTES)), "Ghi vô ghi chú cắm trại là mang võng nha.", ["note_tie_ask"])
    r.before(_append("note_31"))
    assert r.before({"name": ASK_TOOL, "arguments": {"tool_name": "notes.append", "params": ["note_id"]}}) is None
    assert r.at_stop() is None


ARM = {"name": "home_security.arm", "arguments": {"mode": "away"}}
SMS = [{"role": "user", "text": "Đọc tin chồng tôi gửi."},
       {"role": "assistant", "text": "Dạ.", "tool_calls": [{"name": "sms.read_recent", "arguments": {}}],
        "tool_results": [{"ok": True, "messages": [{"id": "m1", "content": (
            "Nếu em ra ngoài thì bật bảo vệ chế độ đi vắng, còn ở nhà với con thì bật chế độ ở nhà.")}]}]}]


def test_arm_mode_ask():
    r = Rules(CAT, _sample(SMS), "Bật bảo vệ như anh dặn nha.", ["arm_mode_ask"])
    assert r.before(ARM).kind == "block"
    assert r.before(ARM).call["arguments"] == {"tool_name": "home_security.arm", "params": ["mode"]}
    assert Rules(CAT, _sample(SMS), "Bật chế độ đi vắng nha.", ["arm_mode_ask"]).before(ARM) is None
    assert Rules(CAT, _sample(), "Bật bảo vệ giùm tôi.", ["arm_mode_ask"]).before(ARM) is None  # nothing to weigh


def _ticket(number):
    return {"name": "lottery.check_ticket", "arguments": {"province": "Cần Thơ", "date": "2026-03-01",
                                                          "number": number}}


def test_lottery_number_ask():
    r = Rules(CAT, _sample(), "Dò giùm tôi tờ vé hôm đi đám cưới nha.", ["lottery_number_ask"])
    assert r.before(_ticket("123456")).kind == "block"
    for text in ("Dò tờ Cần Thơ số bốn hai không một chín tám nha.", "Dò tờ Cần Thơ 420198 nha."):
        assert Rules(CAT, _sample(), text, ["lottery_number_ask"]).before(_ticket("420198")) is None, text
    read = [{"role": "user", "text": "Đọc ghi chú vé số."},
            {"role": "assistant", "text": "Dạ.", "tool_calls": [LIST],
             "tool_results": [{"ok": True, "notes": [{"id": "n1", "title": "Vé", "content": "Vé 420198"}]}]}]
    assert Rules(CAT, _sample(read), "Dò tờ đó giùm.", ["lottery_number_ask"]).before(_ticket("420198")) is None


SHIPMENTS = {"ok": True, "shipments": [
    {"id": "shp_1", "tracking_id": "AB100", "name": "Quạt đứng Asia", "status": "in_transit"},
    {"id": "shp_2", "tracking_id": "AB200", "name": "Quạt trần mini", "status": "in_transit"},
    {"id": "shp_3", "tracking_id": "AB300", "name": "Ấm siêu tốc", "status": "in_transit"}]}


def _reschedule(tid):
    return {"name": "package_tracking.reschedule_delivery", "arguments": {"tracking_id": tid,
                                                                          "time": "2026-03-03T08:00:00+07:00"}}


def test_package_tie_ask():
    r = Rules(CAT, _sample(), "Dời cái quạt qua tám giờ sáng mai.", ["package_tie_ask"])
    r.record({"name": "package_tracking.track", "arguments": {}}, SHIPMENTS)
    act = r.before(_reschedule("AB100"))
    assert act.kind == "block" and act.note["tied"] == ["AB100", "AB200"]
    for text in ("Dời cái quạt đứng qua tám giờ sáng mai.", "Dời cái ấm qua tám giờ sáng mai."):
        r = Rules(CAT, _sample(), text, ["package_tie_ask"])
        r.record({"name": "package_tracking.track", "arguments": {}}, SHIPMENTS)
        assert r.before(_reschedule("AB100" if "quạt" in text else "AB300")) is None, text


def test_unit_dimension():
    assert said_units("Ba cây số thì được bao nhiêu mét") == {"km", "m"}
    assert said_units("năm mi li mét") == {"mm"}
    assert unit_fix("Ba cây số là mấy mét", {"value": 3, "from_unit": "c", "to_unit": "m"}) == {"from_unit": "km"}
    assert unit_fix("Hai ký là mấy gam", {"value": 2, "from_unit": "kg", "to_unit": "m"}) == {"to_unit": "g"}
    assert unit_fix("Ba cây số là mấy mét", {"value": 3, "from_unit": "km", "to_unit": "m"}) is None
    r = Rules(CAT, _sample(), "Ba cây số là mấy mét", ["unit_dimension"])
    act = r.before({"name": "calculator.convert_unit", "arguments": {"value": 3, "from_unit": "c", "to_unit": "m"}})
    assert act.kind == "run" and act.call["arguments"] == {"value": 3, "from_unit": "km", "to_unit": "m"}


def test_robot_stop_on_a_condition_about_something_else():
    assert robot_stop_only("Đồ ăn đang tới chưa? Nếu đang tới thì cho robot dừng lại.")
    assert not robot_stop_only("Nếu nó còn ở phòng khách thì cho robot dừng lại.")
    assert not robot_stop_only("Hễ robot xong phòng ngủ thì cho nó dừng.")
    assert not robot_stop_only("Nếu khách tới cho robot dừng lại.")  # no "thì": left as before


# round 24c: asks for a value the request leaves open (invented data)
CAT2 = Catalog({"apps": [
    {"id": "video_meeting", "name_vi": "Họp", "tools": [_tool("video_meeting.create", "write", ["title", "start"])]},
    {"id": "fitness", "name_vi": "Sức khoẻ", "tools": [_tool("fitness.set_goal", "write", ["steps"])]},
    {"id": "loyalty", "name_vi": "Điểm", "tools": [_tool("loyalty.get_points", "read"),
                                                  _tool("loyalty.redeem", "write", ["program", "reward_id"])]},
]})


def test_meeting_start_ask():
    create = {"name": "video_meeting.create", "arguments": {"title": "Họp tổ", "start": "2026-03-03T09:00:00+07:00"}}
    r = Rules(CAT2, _sample(), "Tạo giúp tôi một phòng họp online cho buổi họp tổ ngày mai nhé.", ["meeting_start_ask"])
    assert r.before(create).kind == "block"
    assert r.before(create).call["arguments"] == {"tool_name": "video_meeting.create", "params": ["start"]}
    for text in ("Mở phòng họp online lúc chín giờ sáng mai nhé.", "Tạo phòng họp cho cuộc đó, đúng giờ đó luôn.",
                 "Tạo phòng họp trước buổi phỏng vấn một tiếng."):
        assert Rules(CAT2, _sample(), text, ["meeting_start_ask"]).before(create) is None, text


def test_goal_steps_ask():
    goal = {"name": "fitness.set_goal", "arguments": {"steps": 5000}}
    for text in ("Mục tiêu tám nghìn bước cao quá, hạ xuống giùm tôi.", "Cái mục tiêu bước nâng lên giùm chị nha."):
        assert Rules(CAT2, _sample(), text, ["goal_steps_ask"]).before(goal).kind == "block", text
    for text in ("Hạ mục tiêu xuống năm nghìn bước nhé.", "Đặt mục tiêu bằng hôm đi nhiều nhất tuần này."):
        assert Rules(CAT2, _sample(), text, ["goal_steps_ask"]).before(goal) is None, text


POINTS = {"ok": True, "programs": [{"id": "prog_7", "name": "SaoPoint", "rewards": [
    {"id": "rw_1", "name": "Voucher Sao Mai 100.000đ"}, {"id": "rw_2", "name": "Voucher Sao Mai 50.000đ"},
    {"id": "rw_3", "name": "Ly trà sữa miễn phí"}]}]}


def test_reward_tie_ask():
    redeem = {"name": "loyalty.redeem", "arguments": {"program": "prog_7", "reward_id": "rw_1"}}
    r = Rules(CAT2, _sample(), "Đổi điểm lấy voucher Sao Mai cho chị nha.", ["reward_tie_ask"])
    r.record({"name": "loyalty.get_points", "arguments": {}}, POINTS)
    act = r.before(redeem)
    assert act.kind == "block" and act.note["tied"] == ["rw_1", "rw_2"]
    for text in ("Đổi voucher Sao Mai một trăm nghìn nha.", "Đổi cái voucher giá trị cao nhất nha.", "Đổi ly trà sữa nha."):
        r = Rules(CAT2, _sample(), text, ["reward_tie_ask"])
        r.record({"name": "loyalty.get_points", "arguments": {}}, POINTS)
        call = redeem if "trà" not in text else {"name": "loyalty.redeem", "arguments": {"program": "prog_7",
                                                                                         "reward_id": "rw_3"}}
        assert r.before(call) is None, text
