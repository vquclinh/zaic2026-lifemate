"""Round 17: days_hours (a stay said in days, sent as hours = the number of days). Invented data."""
from lifemate.agent.rules import Rules, days_hours
from lifemate.io.catalog import Catalog

CAT = Catalog({"apps": [{"id": "parking", "name_vi": "Gửi xe", "tools": [
    {"name": "parking.reserve", "kind": "write", "description": "", "returns": "",
     "parameters": {"type": "object", "required": ["lot_id", "from_time", "hours"],
                    "properties": {"lot_id": {"type": "string"}, "from_time": {"type": "string"},
                                   "hours": {"type": "integer"}}}}]}]})
SAMPLE = {"id": "p1", "context": {"current_time": "2026-10-01T09:00:00+07:00"}, "history": []}


def _run(text, hours, rules=("days_hours",)):
    call = {"name": "parking.reserve", "arguments": {"lot_id": "lot_05", "from_time": "2026-10-02T09:00:00+07:00",
                                                       "hours": hours}}
    return Rules(CAT, SAMPLE, text, list(rules)).before(call)


def test_days_become_hours():
    act = _run("Giữ luôn một chỗ ở bãi sân bay từ chín giờ sáng mai, tôi gửi năm ngày.", 5)
    assert act.kind == "run" and act.rule == "days_hours" and act.call["arguments"]["hours"] == 120
    assert _run("gửi xe 3 ngày nha", 3).call["arguments"]["hours"] == 72
    assert _run("gửi một tuần", 1).call["arguments"]["hours"] == 168


def test_left_alone():
    assert _run("tôi gửi xe ba ngày", 72) is None          # already right
    assert _run("giữ chỗ ba tiếng nhé", 3) is None         # hours said as hours
    assert _run("hai ngày nữa giữ chỗ hai tiếng", 2) is None  # a date offset, not a stay
    assert _run("tôi gửi năm ngày", 5, rules=()) is None    # switched off
    assert days_hours("đi hai ngày rồi gửi thêm ba ngày", 2) is None   # two stays: unclear


# wallet_branch ----------------------------------------------------------------------------------------------------
from lifemate.agent.rules import wallet_branches  # noqa: E402

TEXT = ("Nếu ví đủ thì trả tiền nước bằng ví và nhắn SMS cho Bố là đã đóng, còn thiếu thì trả bằng ngân hàng và "
        "nhắc tôi tám giờ tối nay nạp ví.")
WCAT = Catalog({"apps": [
    {"id": "bill_payment", "name_vi": "Hoá đơn", "tools": [
        {"name": "bill_payment.pay", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"bill_id": {"type": "string"}, "source": {"type": "string"}}}}]},
    {"id": "sms", "name_vi": "SMS", "tools": [
        {"name": "sms.send", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"contact_id": {"type": "string"}}}}]},
    {"id": "contacts", "name_vi": "Danh bạ", "tools": [
        {"name": "contacts.search", "kind": "read", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]},
    {"id": "reminders", "name_vi": "Nhắc việc", "tools": [
        {"name": "reminders.create", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}]}]})


def _after_pay(source, call_name):
    r = Rules(WCAT, SAMPLE, TEXT, ["wallet_branch"])
    pay = {"name": "bill_payment.pay", "arguments": {"bill_id": "bill_01", "source": source}}
    assert r.before(pay) is None
    r.record(pay, {"ok": True, "bill": {"id": "bill_01", "paid": True}})
    return r.before({"name": call_name, "arguments": {}})


def test_wallet_branch():
    assert wallet_branches(TEXT) == {"enough": "sms", "short": "reminder"}
    act = _after_pay("ewallet", "reminders.create")
    assert act.kind == "block" and "e-wallet" in act.feedback
    assert _after_pay("ewallet", "contacts.search") is None and _after_pay("ewallet", "sms.send") is None
    assert _after_pay("bank", "sms.send").kind == "block" and _after_pay("bank", "contacts.search").kind == "block"
    assert _after_pay("bank", "reminders.create") is None
    r = Rules(WCAT, SAMPLE, TEXT, ["wallet_branch"])       # nothing paid yet: no opinion
    assert r.before({"name": "reminders.create", "arguments": {}}) is None
    assert wallet_branches("Trả tiền nước bằng ví, ví không đủ thì lấy ngân hàng, xong nhắn SMS cho Tuấn.") is None


# meeting_no_join, known_email ---------------------------------------------------------------------------------------
MCAT = Catalog({"apps": [
    {"id": "video_meeting", "name_vi": "Họp", "tools": [
        {"name": "video_meeting.create", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"title": {"type": "string"}}}},
        {"name": "video_meeting.join", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"meeting_id": {"type": "string"}}}}]},
    {"id": "email", "name_vi": "Email", "tools": [
        {"name": "email.create_draft", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"to": {"type": "array"}}}}]},
    {"id": "contacts", "name_vi": "Danh bạ", "tools": [
        {"name": "contacts.search", "kind": "read", "description": "", "returns": "",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]}]})


def test_meeting_no_join():
    r = Rules(MCAT, SAMPLE, "mở một phòng họp online ba giờ chiều nay, mời chị ấy vào luôn", ["meeting_no_join"])
    join = {"name": "video_meeting.join", "arguments": {"meeting_id": "meet_03"}}
    assert r.before(join) is None                      # nothing created this turn: joining is the request
    create = {"name": "video_meeting.create", "arguments": {"title": "Họp"}}
    r.record(create, {"ok": True, "meeting": {"id": "meet_03"}})
    assert r.before(join).kind == "block" and r.before(join) is None   # once


def test_known_email():
    draft = {"name": "email.create_draft", "arguments": {"to": ["chiha@example.test"]}}
    r = Rules(MCAT, SAMPLE, "gửi cho chị Hà bên Minh Phát, để nháp", ["known_email"])
    act = r.before(draft)
    assert act.kind == "block" and "chiha@example.test" in act.feedback and r.before(draft) is None
    r = Rules(MCAT, SAMPLE, "gửi cho chị Hà bên Minh Phát, để nháp", ["known_email"])
    r.record({"name": "contacts.search", "arguments": {}},
             {"ok": True, "contacts": [{"id": "c_01", "name": "Hà", "email": "ChiHa@example.test"}]})
    assert r.before(draft) is None                     # read from a result (case does not matter)
    for said in ("gửi team chấm qa a còng example chấm test", "gửi vô PDFs an còng example trên test"):
        assert Rules(MCAT, SAMPLE, said, ["known_email"]).before(draft) is None   # dictated
