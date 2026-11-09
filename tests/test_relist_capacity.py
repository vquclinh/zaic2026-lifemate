"""Round 18: failed_relist (a call the app turned down as not found is followed by a listing read) and
capacity_check (a write past what a listing says is left is not run). Invented data."""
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
    {"id": "coach", "name_vi": "Vé xe", "tools": [_tool("coach.search", "read"),
                                                  _tool("coach.book", "write", ["trip_id"])]},
    {"id": "books", "name_vi": "Thư viện", "tools": [_tool("books.search", "read"),
                                                     _tool("books.reserve", "write", ["book_id"])]},
    {"id": "garage", "name_vi": "Bãi xe", "tools": [_tool("garage.find", "read"),
                                                    _tool("garage.reserve", "write", ["lot_id"])]},
]})
SAMPLE = {"id": "r1", "context": {"current_time": "2026-10-01T09:00:00+07:00"}, "history": []}
NOT_FOUND = {"ok": True, "done": False, "message": "Không tìm thấy mã XYZ."}


def test_failed_relist_inserts_the_listing_once():
    r = Rules(CAT, SAMPLE, "Xem giá cổ phiếu Sao Mai giúp mình.", ["failed_relist"])
    call = {"name": "stocks.get_quote", "arguments": {"symbol": "XYZ"}}
    act = r.after(call, NOT_FOUND)
    assert act.kind == "insert" and act.call == {"name": "stocks.get_portfolio", "arguments": {}}
    assert r.fired == ["failed_relist"]
    assert r.after(call, NOT_FOUND) is None                                      # only once


def test_failed_relist_left_alone():
    call = {"name": "stocks.get_quote", "arguments": {"symbol": "XYZ"}}
    assert Rules(CAT, SAMPLE, "x", []).after(call, NOT_FOUND) is None            # switched off
    r = Rules(CAT, SAMPLE, "x", ["failed_relist"])
    assert r.after(call, {"ok": True, "price": 12.5}) is None                    # a normal result
    assert r.after(call, {"ok": True, "done": False, "message": "Đã ghi nhận."}) is None


def _with(listing_call, result, enabled=("capacity_check",)):
    r = Rules(CAT, SAMPLE, "x", list(enabled))
    r.record(listing_call, result)
    return r


def test_capacity_blocks_past_what_is_left_once():
    r = _with({"name": "coach.search", "arguments": {}},
              {"ok": True, "trips": [{"id": "tr_7", "operator": "Xe Hoàng Lan", "seats_left": 1}]})
    book = {"name": "coach.book", "arguments": {"trip_id": "tr_7", "seats": 2}}
    act = r.before(book)
    assert act.kind == "block" and act.rule == "capacity_check" and "only 1 left" in act.feedback
    assert r.before(book) is None                                                # only once
    r = _with({"name": "coach.search", "arguments": {}},
              {"ok": True, "trips": [{"id": "tr_7", "operator": "Xe Hoàng Lan", "seats_left": 2}]})
    assert r.before(book) is None                                                # enough left


def test_capacity_without_count_means_one():
    r = _with({"name": "garage.find", "arguments": {}},
              {"ok": True, "lots": [{"id": "lot_3", "name": "Bãi Hoa Sen", "available_spots": 0}]})
    assert r.before({"name": "garage.reserve", "arguments": {"lot_id": "lot_3"}}).kind == "block"


def test_capacity_left_alone():
    r = _with({"name": "books.search", "arguments": {}},
              {"ok": True, "books": [{"id": "bk_1", "title": "Sông xa", "available": False}]})
    assert r.before({"name": "books.reserve", "arguments": {"book_id": "bk_1"}}) is None  # waitlist is fine
    r = _with({"name": "coach.search", "arguments": {}},
              {"ok": True, "trips": [{"id": "tr_7", "seats_left": 0}]}, enabled=())
    assert r.before({"name": "coach.book", "arguments": {"trip_id": "tr_7"}}) is None    # switched off
    r = _with({"name": "coach.search", "arguments": {}}, {"ok": True, "trips": [{"id": "tr_7", "seats_left": 0}]})
    assert r.before({"name": "coach.book", "arguments": {"trip_id": "tr_9"}}) is None    # not a listed item
