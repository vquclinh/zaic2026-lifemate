"""Round 22, rules for train-only apps: robot_stop_quiet, log_past (and pm_hour leaving such logs alone), relist_once,
door_not_camera, rule_check and scene_status. Invented data."""
from lifemate.agent.rules import Rules, robot_stop_only
from lifemate.io.catalog import Catalog


def _tool(name, kind, required=(), optional=()):
    props = {k: {"type": "string"} for k in (*required, *optional)}
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": list(required), "properties": props}}


CAT = Catalog({"apps": [
    {"id": "robot_vacuum", "name_vi": "Robot", "tools": [_tool("robot_vacuum.get_status", "read"),
                                                        _tool("robot_vacuum.stop", "write")]},
    {"id": "medication", "name_vi": "Thuốc", "tools": [_tool("medication.log_taken", "write", ["schedule_id", "time"])]},
    {"id": "calendar", "name_vi": "Lịch", "tools": [_tool("calendar.list_events", "read", (), ["date_from", "date_to"])]},
    {"id": "home_security", "name_vi": "An ninh", "tools": [_tool("home_security.get_camera", "read", (), ["location"])]},
    {"id": "door_lock", "name_vi": "Khoá", "tools": [_tool("door_lock.list_locks", "read")]},
    {"id": "home_automation", "name_vi": "Hẹn giờ", "tools": [_tool("home_automation.list_rules", "read"),
                                                             _tool("home_automation.create_rule", "write",
                                                                   ["device_id", "action", "time"])]},
    {"id": "smart_home", "name_vi": "Nhà", "tools": [_tool("smart_home.get_status", "read"),
                                                    _tool("smart_home.scene_run", "write", ["scene_id"])]},
]})
SAMPLE = {"id": "r1", "context": {"current_time": "2026-10-01T07:10:00+07:00"}, "history": []}
STATUS = {"name": "robot_vacuum.get_status", "arguments": {}}


def test_robot_stop_only():
    assert robot_stop_only("Con robot ồn quá, cho nó về sạc đi em.")
    for text in ("Pin con robot còn trên nửa thì dừng nó lại.", "Robot dọn xong chưa em? Xong thì dừng nhé.",
                 "Nếu robot đang chạy thì dừng lại.", "Cho robot hút phòng khách đi."):
        assert not robot_stop_only(text), text


def test_robot_stop_quiet_blocks_the_status_read_once():
    r = Rules(CAT, SAMPLE, "Dừng con robot lại giúp anh, anh đang họp.", ["robot_stop_quiet"])
    assert r.before(STATUS).kind == "block"
    assert r.before(STATUS) is None
    assert Rules(CAT, SAMPLE, "Pin robot dưới bốn chục thì dừng nó.", ["robot_stop_quiet"]).before(STATUS) is None
    assert Rules(CAT, SAMPLE, "Dừng con robot lại giúp anh.", []).before(STATUS) is None


def _log(t):
    return {"name": "medication.log_taken", "arguments": {"schedule_id": "med_9", "time": t}}


def test_log_past_moves_a_future_log_12_hours_back():
    r = Rules(CAT, SAMPLE, "Ghi là chị uống thuốc lúc bảy giờ rồi.", ["log_past"])
    act = r.before(_log("2026-10-01T19:00:00+07:00"))
    assert act.kind == "run" and act.call["arguments"]["time"] == "2026-10-01T07:00:00+07:00"
    assert r.before(_log("2026-10-01T06:30:00+07:00")) is None                 # already past
    assert r.before(_log("2026-10-01T20:00:00+07:00")) is None                 # 08:00 is later than now too


def test_pm_hour_leaves_a_log_in_the_past():
    sample = {"id": "r2", "context": {"current_time": "2026-10-01T07:10:00+07:00"},
              "history": [{"role": "user", "text": "Tối qua chị ngủ muộn."}, {"role": "assistant", "text": "Dạ."}]}
    text = "Ghi là chị uống thuốc lúc sáu giờ rưỡi nhé."
    on = Rules(CAT, sample, text, ["pm_hour", "log_past"]).before(_log("2026-10-01T06:30:00+07:00"))
    off = Rules(CAT, sample, text, ["pm_hour"]).before(_log("2026-10-01T06:30:00+07:00"))
    assert on is None
    assert off is not None and off.call["arguments"]["time"] == "2026-10-01T18:30:00+07:00"


EVENTS = {"ok": True, "events": [{"id": "evt_1", "title": "Họp nhóm"}]}


def test_relist_once_blocks_a_wider_listing_after_items_were_listed():
    r = Rules(CAT, SAMPLE, "Xem lịch hôm nay của anh.", ["relist_once"])
    r.record({"name": "calendar.list_events", "arguments": {"date_from": "2026-10-01", "date_to": "2026-10-01"}},
             EVENTS)
    act = r.before({"name": "calendar.list_events", "arguments": {}})
    assert act.kind == "block"
    r = Rules(CAT, SAMPLE, "Xem lịch hôm nay và mai.", ["relist_once"])
    r.record({"name": "calendar.list_events", "arguments": {"date_from": "2026-10-01"}}, EVENTS)
    assert r.before({"name": "calendar.list_events", "arguments": {"date_from": "2026-10-02"}}) is None  # other date
    r = Rules(CAT, SAMPLE, "Xem lịch hôm nay.", ["relist_once"])
    r.record({"name": "calendar.list_events", "arguments": {"date_from": "2026-10-01"}}, {"ok": True, "events": []})
    assert r.before({"name": "calendar.list_events", "arguments": {}}) is None  # empty: left to empty_relax


CAMERA = {"name": "home_security.get_camera", "arguments": {"location": "ban công"}}


def test_door_not_camera_reads_the_locks():
    act = Rules(CAT, SAMPLE, "Kiểm tra cửa ban công còn mở không em.", ["door_not_camera"]).before(CAMERA)
    assert act.kind == "replace" and act.call == {"name": "door_lock.list_locks", "arguments": {}}
    assert Rules(CAT, SAMPLE, "Xem camera cửa ban công giúp anh.", ["door_not_camera"]).before(CAMERA) is None
    assert Rules(CAT, SAMPLE, "Ngoài ban công có ai không em.", ["door_not_camera"]).before(CAMERA) is None


RULE = {"name": "home_automation.create_rule", "arguments": {"device_id": "light_1", "action": "off", "time": "23:00"}}


def test_rule_check_reads_the_rules_first():
    act = Rules(CAT, SAMPLE, "Đèn hiên chưa có hẹn tắt thì cài tắt lúc mười một giờ.", ["rule_check"]).before(RULE)
    assert act.kind == "insert" and act.call["name"] == "home_automation.list_rules"
    assert Rules(CAT, SAMPLE, "Cài cho đèn hiên tự tắt lúc mười một giờ.", ["rule_check"]).before(RULE) is None
    r = Rules(CAT, SAMPLE, "Đèn hiên chưa có hẹn tắt thì cài tắt lúc mười một giờ.", ["rule_check"])
    r.record({"name": "home_automation.list_rules", "arguments": {}}, {"ok": True, "rules": []})
    assert r.before(RULE) is None


ASK = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "smart_home.scene_run", "params": ["scene_id"]}}


def test_scene_status_reads_the_home_before_asking():
    r = Rules(CAT, SAMPLE, "Bật chế độ nào dịu mắt hơn đi em.", ["scene_status"])
    act = r.before(ASK)
    assert act.kind == "insert" and act.call["name"] == "smart_home.get_status"
    r.record(act.call, {"ok": True, "devices": []})
    assert r.before(ASK) is None


CAT2 = Catalog({"apps": [
    {"id": "home_security", "name_vi": "An ninh", "tools": [_tool("home_security.get_camera", "read", (), ["location"])]},
    {"id": "chat_ott", "name_vi": "Chat", "tools": [_tool("chat_ott.list_chats", "read"),
                                                   _tool("chat_ott.send_message", "write", ["chat_id", "content"])]},
]})
UP = {"ok": True, "cameras": [{"id": "cam_1", "location": "cổng", "online": True, "recording": True}]}
DOWN = {"ok": True, "cameras": [{"id": "cam_1", "location": "cổng", "online": False, "recording": False}]}
CHATS = {"name": "chat_ott.list_chats", "arguments": {}}


def _cam(text, result, rules=("camera_branch",)):
    r = Rules(CAT2, SAMPLE, text, list(rules))
    r.record({"name": "home_security.get_camera", "arguments": {"location": "cổng"}}, result)
    return r.before(CHATS)


def test_camera_branch_does_nothing_when_the_state_does_not_match():
    assert _cam("Camera cổng rớt mạng thì nhắn anh Tư về coi nhà nha.", UP).kind == "block"
    assert _cam("Camera cổng còn ghi hình thì nhắn anh Tư yên tâm nha.", DOWN).kind == "block"


def test_camera_branch_acts_when_it_matches_or_both_branches_are_said():
    assert _cam("Camera cổng rớt mạng thì nhắn anh Tư về coi nhà nha.", DOWN) is None
    assert _cam("Camera cổng còn ghi hình thì nhắn anh Tư yên tâm nha.", UP) is None
    assert _cam("Camera cổng rớt mạng thì nhắn anh Tư, không thì nhắn chị Ba.", UP) is None
    assert _cam("Camera cổng còn chạy không, rớt mạng thì nhắn anh Tư nha.", DOWN) is None
    assert _cam("Camera cổng rớt mạng thì nhắn anh Tư về coi nhà nha.", UP, ()) is None


CAT3 = Catalog({"apps": [
    {"id": "food_delivery", "name_vi": "Đồ ăn", "tools": [_tool("food_delivery.place_order", "write",
                                                               ["restaurant_id", "items"], ["payment"])]},
    {"id": "contacts", "name_vi": "Danh bạ", "tools": [_tool("contacts.search", "read", (), ["query"])]},
    {"id": "video_meeting", "name_vi": "Họp", "tools": [_tool("video_meeting.list_meetings", "read"),
                                                       _tool("video_meeting.join", "write", ["meeting_id"])]},
    {"id": "calculator", "name_vi": "Máy tính", "tools": [_tool("calculator.calculate", "read", ["expression"])]},
]})
ORDER = {"name": "food_delivery.place_order", "arguments": {"restaurant_id": "rest_1", "items": [], "payment": "ewallet"}}


def test_payment_unsaid_drops_a_payment_nobody_chose():
    act = Rules(CAT3, SAMPLE, "Đặt hai tô phở bên quán Lá Me giúp anh.", ["payment_unsaid"]).before(ORDER)
    assert act.kind == "run" and "payment" not in act.call["arguments"]
    for text in ("Đặt hai tô phở bên Lá Me, trả bằng ví nha.", "Đặt phở bên Lá Me, thanh toán tiền mặt."):
        assert Rules(CAT3, SAMPLE, text, ["payment_unsaid"]).before(ORDER) is None, text


def test_contact_known_blocks_a_search_for_a_contact_the_history_shows():
    sample = {"id": "r3", "context": {"current_time": "2026-10-01T07:10:00+07:00"}, "history": [
        {"role": "user", "text": "Tìm số của Út giúp anh."},
        {"role": "assistant", "text": "Dạ.", "tool_calls": [{"name": "contacts.search", "arguments": {"query": "Út"}}],
         "tool_results": [{"ok": True, "contacts": [{"id": "c_77", "name": "Út Nhỏ"}, {"id": "c_78", "name": "Bình An"}]}]}]}
    r = Rules(CAT3, sample, "Nhắn thằng Út vô họp luôn.", ["contact_known"])
    act = r.before({"name": "contacts.search", "arguments": {"query": "thằng Út"}})
    assert act.kind == "block" and "c_77" in act.feedback
    assert r.before({"name": "contacts.search", "arguments": {"query": "thằng Út"}}) is None    # once
    assert r.before({"name": "contacts.search", "arguments": {"query": "Hạnh"}}) is None        # not in the history
    assert r.before({"name": "contacts.search", "arguments": {"query": "anh"}}) is None         # no name word
    assert Rules(CAT3, SAMPLE, "Nhắn Út.", ["contact_known"]).before(
        {"name": "contacts.search", "arguments": {"query": "Út"}}) is None                      # no history


ASK_JOIN = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "video_meeting.join", "params": ["meeting_id"]}}
MEETINGS = {"ok": True, "meetings": [{"id": "meet_1", "title": "Họp A", "start": "2026-10-01T08:00:00+07:00"},
                                     {"id": "meet_2", "title": "Họp B", "start": "2026-10-01T13:00:00+07:00"},
                                     {"id": "meet_3", "title": "Họp C", "start": "2026-10-01T13:00:00+07:00"}]}


def test_meeting_list_ask_lists_before_asking():
    r = Rules(CAT3, SAMPLE, "Vô giùm anh cuộc họp online nha.", ["meeting_list_ask"])
    act = r.before(ASK_JOIN)
    assert act.kind == "insert" and act.call["name"] == "video_meeting.list_meetings"
    r.record(act.call, MEETINGS)
    assert r.before(ASK_JOIN) is None


def test_meeting_time_joins_the_one_meeting_at_the_said_time():
    def run(text):
        r = Rules(CAT3, SAMPLE, text, ["meeting_time"])
        r.record({"name": "video_meeting.list_meetings", "arguments": {}}, MEETINGS)
        return r.before(ASK_JOIN)
    act = run("Vào cuộc họp tám giờ hộ anh.")
    assert act.kind == "replace" and act.call == {"name": "video_meeting.join", "arguments": {"meeting_id": "meet_1"}}
    assert run("Vào cuộc họp lúc một giờ hộ anh.") is None                     # two at 13:00
    assert run("Vào cuộc họp hộ anh.") is None                                 # no time said
    assert run("Họp tám giờ hay một giờ ấy, vào giúp anh.") is None             # two times said


def test_calc_clock_blocks_clock_times_and_dates():
    r = Rules(CAT3, SAMPLE, "Còn mấy tiếng nữa tới họp?", ["calc_clock"])
    for e in ("72+9:30-9:00", "2026-11-23T09:30:00+07:00-2026-11-20T09:00:00+07:00"):
        assert r.before({"name": "calculator.calculate", "arguments": {"expression": e}}).kind == "block", e
    assert r.before({"name": "calculator.calculate", "arguments": {"expression": "3*24+0.5"}}) is None
