"""Round 16 rule family (lifemate/agent/rules.py): event_end. Every sentence here is invented."""
from test_round12 import C, _hist, _sample, _tool

from lifemate.agent.rules import Rules, id_digit_lengths, id_style
from lifemate.io.catalog import Catalog

DT = {"type": "string", "format": "date-time"}
CAL = Catalog({"apps": [{"id": "calendar", "tools": [
    _tool("calendar.list_events", "read", {"date_from": {"type": "string"}}, returns="events[]: id, title, start"),
    _tool("calendar.create_event", "write", {"title": {"type": "string"}, "start": DT, "end": DT},
          required=["title", "start"])]},
    {"id": "reminders", "tools": [
        _tool("reminders.create", "write", {"title": {"type": "string"}, "time": DT}, required=["title", "time"]),
        _tool("reminders.list", "read", returns="reminders[]: id, title, time")]}]})
START = "2026-10-02T15:00:00+07:00"


def _rules(history=()):
    return Rules(CAL, _sample(history), "thêm lịch họp nhóm ba giờ chiều mai", ["event_end"])


def test_id_style():
    assert id_style(id_digit_lengths({"events": [{"id": "evt_03"}, {"id": "evt_11"}]})) == "seq2"
    assert id_style(id_digit_lengths({"events": [{"id": "evt_03"}, {"id": "evt_4410"}]})) == "rand"
    assert id_style(id_digit_lengths({"events": []})) is None


def test_adds_end_in_the_seq2_batch():
    r = _rules()
    r.record(C("calendar.list_events"), {"events": [{"id": "evt_01", "title": "Họp", "start": START}]})
    act = r.before(C("calendar.create_event", title="Họp nhóm", start=START))
    assert act is not None and act.kind == "run" and act.rule == "event_end"
    assert act.call["arguments"]["end"] == "2026-10-02T16:00:00+07:00"


def test_ids_from_the_history_count():
    r = _rules(_hist([(C("reminders.list"), {"reminders": [{"id": "rem_02", "title": "Uống nước"}]})]))
    act = r.before(C("calendar.create_event", title="Họp nhóm", start=START))
    assert act is not None and act.call["arguments"]["end"] == "2026-10-02T16:00:00+07:00"


def test_leaves_the_rand_batch_and_unknown_style_alone():
    r = _rules()
    r.record(C("calendar.list_events"), {"events": [{"id": "evt_4410", "title": "Họp", "start": START}]})
    assert r.before(C("calendar.create_event", title="Họp nhóm", start=START)) is None
    assert _rules().before(C("calendar.create_event", title="Họp nhóm", start=START)) is None  # no ID seen yet


def test_keeps_a_given_end_and_other_tools():
    r = _rules()
    r.record(C("calendar.list_events"), {"events": [{"id": "evt_01", "title": "Họp", "start": START}]})
    assert r.before(C("calendar.create_event", title="Họp", start=START, end="2026-10-02T17:00:00+07:00")) is None
    assert r.before(C("reminders.create", title="Họp", time=START)) is None


def test_off_unless_enabled():
    r = Rules(CAL, _sample(), "x", [])
    r.record(C("calendar.list_events"), {"events": [{"id": "evt_01", "title": "Họp", "start": START}]})
    assert r.before(C("calendar.create_event", title="Họp nhóm", start=START)) is None
