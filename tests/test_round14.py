"""Round 14 rule families (lifemate/agent/rules.py): origin_location, no_repeat, empty_relax, weather_more. Every
sentence here is invented."""
import json

import pytest
from conftest import needs_data
from test_round12 import CAT, C, _sample, _tool

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.rules import Rules, all_empty, city_code, empty_weather_branch, location_city, names_city
from lifemate.guard import Guard, GuardConfig
from lifemate.io.catalog import Catalog
from lifemate.llm.base import ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder

DANANG, HANOI, SAIGON = {"lat": 16.06, "lng": 108.22}, {"lat": 21.02, "lng": 105.83}, {"lat": 10.78, "lng": 106.70}
FLY = Catalog({"apps": [{"id": "flights", "tools": [
    _tool("flights.search", "read", {"origin": {"type": "string", "description": "Điểm đi: mã IATA (SGN, HAN, DAD)"},
                                     "destination": {"type": "string", "description": "Điểm đến: mã IATA"},
                                     "date": {"type": "string"}}, required=["origin", "destination", "date"],
          returns="flights[]"),
    _tool("train.search", "read", {"origin": {"type": "string", "description": "Ga đi"},
                                   "destination": {"type": "string"}}, required=["origin", "destination"])]}]})


def _loc_sample(location):
    s = _sample()
    s["context"]["location"] = location
    return s


@pytest.mark.parametrize("value, code", [("HAN", "HAN"), ("Hà Nội", "HAN"), ("TP.HCM", "SGN"), ("Sài Gòn", "SGN"),
                                         ("sgn", "SGN"), ("Đà Nẵng", "DAD"), ("Huế", None), ("", None), (None, None)])
def test_city_code(value, code):
    assert city_code(value) == code


def test_location_city():
    assert (location_city(DANANG), location_city(HANOI), location_city(SAIGON)) == ("DAD", "HAN", "SGN")
    assert location_city({"lat": 12.24, "lng": 109.19}) is None  # Nha Trang: no known airport city within 150 km
    assert location_city(None) is None and location_city({}) is None


def test_names_city():
    assert names_city("bay từ Hà Nội vô", "HAN") and names_city("chuyến từ HAN", "HAN")
    assert not names_city("đặt vé đi Sài Gòn", "HAN")


@pytest.mark.parametrize("text", ["đặt một vé đi Sài Gòn thứ sáu", "kiếm chuyến rẻ nhất vô thành phố ngày mười",
                                  "lấy hai vé đi Hồ Chí Minh nha"])
def test_origin_location_uses_the_users_city(text):
    r = Rules(FLY, _loc_sample(DANANG), text, ["origin_location"])
    act = r.before(C("flights.search", origin="HAN", destination="SGN", date="2026-12-04"))
    assert act.kind == "run" and act.call["arguments"] == {"origin": "DAD", "destination": "SGN", "date": "2026-12-04"}


def test_origin_location_leaves_alone():
    call = C("flights.search", origin="HAN", destination="SGN", date="2026-12-04")
    assert Rules(FLY, _loc_sample(DANANG), "bay từ Hà Nội vô Sài Gòn", ["origin_location"]).before(call) is None
    assert Rules(FLY, _loc_sample(HANOI), "đi Sài Gòn", ["origin_location"]).before(call) is None  # already right
    back = C("flights.search", origin="HAN", destination="DAD", date="2026-12-04")
    assert Rules(FLY, _loc_sample(DANANG), "vé về nhà", ["origin_location"]).before(back) is None  # flying home
    assert Rules(FLY, _loc_sample(None), "đi Sài Gòn", ["origin_location"]).before(call) is None  # no location
    told = _loc_sample(DANANG)
    told["history"] = [{"role": "user", "audio_text": "..."},
                       {"role": "assistant", "text": "Chuyến từ Hà Nội lúc chín giờ còn chỗ.", "tool_calls": []}]
    assert Rules(FLY, told, "đặt vé đó đi Sài Gòn", ["origin_location"]).before(call) is None  # said in history
    assert Rules(FLY, _loc_sample(DANANG), "đi Sài Gòn", []).before(call) is None  # rule off
    train = C("train.search", origin="Hà Nội", destination="Huế")
    assert Rules(FLY, _loc_sample(DANANG), "đi Huế", ["origin_location"]).before(train) is None  # not an airport


def test_no_repeat_blocks_a_same_read_of_this_turn_once():
    r = Rules(CAT, _sample(), "", ["no_repeat"])
    first = C("bike_rental.find_bikes", near="Hồ Sen")
    assert r.before(first) is None
    r.record(first, {"ok": True, "bikes": []})
    act = r.before(first)
    assert act.kind == "block" and "already called in this turn" in act.feedback
    assert r.before(first) is None  # asked again after the message: let through
    assert r.before(C("bike_rental.find_bikes", near="Cầu Đá")) is None  # other arguments
    assert r.before(C("bike_rental.reserve", bike_id="bike_1")) is None  # writes are never blocked here


@pytest.mark.parametrize("result, empty", [({"ok": True, "bikes": []}, True), ({"ok": True, "a": [], "b": []}, True),
                                           ({"ok": True, "bikes": [{"id": "b"}]}, False), ({"ok": True}, False),
                                           ({"ok": False, "bikes": []}, False), ("x", False)])
def test_all_empty(result, empty):
    assert all_empty(result) is empty


def test_empty_relax_runs_the_read_again_without_its_filters():
    r = Rules(CAT, _sample(), "", ["empty_relax"])
    call = C("bike_rental.find_bikes", near="Hồ Seng")
    r.record(call, {"ok": True, "bikes": []})
    act = r.after(call, {"ok": True, "bikes": []})
    assert act.kind == "insert" and act.call == C("bike_rental.find_bikes")
    r.record(act.call, {"ok": True, "bikes": []})
    assert r.after(C("bike_rental.find_bikes", near="Cầu Đá"), {"ok": True, "bikes": []}) is None  # once per tool


def test_empty_relax_leaves_alone():
    off = Rules(CAT, _sample(), "", [])
    assert off.after(C("bike_rental.find_bikes", near="x"), {"ok": True, "bikes": []}) is None
    r = Rules(CAT, _sample(), "", ["empty_relax"])
    assert r.after(C("bike_rental.find_bikes", near="x"), {"ok": True, "bikes": [{"id": "b"}]}) is None  # found
    assert r.after(C("bike_rental.find_bikes"), {"ok": True, "bikes": []}) is None  # nothing to drop
    assert r.after(C("alarm.list"), {"ok": True, "alarms": []}) is None
    assert r.after(C("bike_rental.reserve", bike_id="x"), {"ok": True, "items": []}) is None  # a write
    flights = Rules(FLY, _sample(), "", ["empty_relax"])  # only required arguments: nothing to relax
    assert flights.after(C("flights.search", origin="DAD", destination="HAN", date="2026-12-08"),
                         {"ok": True, "flights": []}) is None


@pytest.mark.parametrize("text", ["Nếu mai mưa thì dời buổi chạy, không mưa thì giữ nghiêm.",
                                  "Mai mưa thì hoãn tưới cây, còn không mưa thì cứ giữ nguyên nha.",
                                  "Mai mà mưa thì huỷ buổi dã ngoại, không mưa thì giữ nghiêng nhé."])
def test_weather_more_accepts_one_word_keep(text):
    assert empty_weather_branch(text, loose=True) == "dry"


def test_weather_more_is_not_too_loose():
    assert empty_weather_branch("Mai mưa thì hoãn, không mưa thì giữ chỗ bàn sáu người.", loose=True) is None
    assert empty_weather_branch("Nếu mai mưa thì dời buổi chạy, không mưa thì giữ nghiêm.") is None  # strict


def test_weather_more_blocks_reads_after_the_empty_branch():
    text = "Mai mà mưa thì huỷ lịch đá bóng rồi báo cho Vinh nhé."
    for enabled, blocked in ((["weather_branch"], False), (["weather_branch", "weather_more"], True)):
        r = Rules(CAT, _sample(), text, enabled)
        r.record(C("weather.get_forecast", date="2026-10-02"), {"ok": True, "forecast": [{"rain": False}]})
        act = r.before(C("contacts.search", query="Vinh"))
        assert (act is not None and act.kind == "block") is blocked
        assert r.before(C("weather.get_forecast", date="2026-10-02")) is None  # the weather itself: never


def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


@needs_data
def test_loop_runs_the_relaxed_read_and_records_it(train):
    split, catalog, zaic = train
    s = next(x for x in split.samples if "contacts" in x["context"]["installed_apps"] and not x.get("history")
             and "query" not in catalog.required_params("contacts.search"))
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    conv = PromptBuilder(catalog).build(s, {}, ["gọi cho chú Xê Ri"])
    llm = ScriptedLLM([_call("contacts.search", query="Xê Ri Không Có Thật"), _call("stop")])
    rules = Rules(catalog, s, "gọi cho chú Xê Ri", ["empty_relax"])
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(), rules=rules)
    assert [c["arguments"] for c in trace.calls] == [{"query": "Xê Ri Không Có Thật"}, {}]
    assert env.get_tool_calls() == trace.calls  # every executed call is in the submission
    assert trace.steps[1]["rule"]["rule"] == "empty_relax"
    roles = [m["role"] for m in conv.messages()[2:]]
    assert roles[:4] == ["assistant", "tool", "assistant", "tool"]  # the relaxed read is shown as a call + result
