"""Round 18: alert_offset ("lên thêm / xuống ... thì báo" is relative to the current price). Invented data."""
from lifemate.agent.rules import Rules
from lifemate.io.catalog import Catalog


def _tool(name, kind):
    return {"name": name, "kind": kind, "description": "", "returns": "",
            "parameters": {"type": "object", "required": [], "properties": {}}}


CAT = Catalog({"apps": [{"id": "shares", "name_vi": "Cổ phiếu", "tools": [
    _tool("shares.get_portfolio", "read"), _tool("shares.set_price_alert", "write")]}]})
SAMPLE = {"id": "a1", "context": {"current_time": "2026-10-01T09:00:00+07:00"}, "history": []}
HOLD = {"ok": True, "holdings": [{"symbol": "ZHM", "name": "CTCP Hoa Mai", "price": 30000}]}


def _rules(text):
    r = Rules(CAT, SAMPLE, text, ["alert_offset"])
    r.record({"name": "shares.get_portfolio", "arguments": {}}, HOLD)
    return r


def test_alert_at_the_current_price_is_moved_and_paired():
    r = _rules("Mã Hoa Mai lên thêm hai nghìn hay xuống hai nghìn thì báo mình nhé.")
    act = r.before({"name": "shares.set_price_alert", "arguments": {"symbol": "ZHM", "price": 30000,
                                                                    "direction": "above"}})
    assert act.kind == "run" and act.call["arguments"]["price"] == 32000
    done = {"ok": True, "alert": {"id": "al_1"}}
    pair = r.after(act.call, done)
    assert pair.kind == "insert" and pair.call["arguments"] == {"symbol": "ZHM", "price": 28000, "direction": "below"}
    assert r.after(pair.call, done) is None                        # the pair is not paired again


def test_left_alone():
    r = _rules("Mã Hoa Mai xuống dưới hai mươi tám nghìn thì báo mình.")   # an absolute threshold
    assert r.before({"name": "shares.set_price_alert", "arguments": {"symbol": "ZHM", "price": 30000,
                                                                     "direction": "below"}}) is None
    r = _rules("Mã Hoa Mai lên thêm hai nghìn thì báo mình nhé.")          # one direction: no pair
    call = {"name": "shares.set_price_alert", "arguments": {"symbol": "ZHM", "price": 32000, "direction": "above"}}
    assert r.before(call) is None and r.after(call, {"ok": True}) is None
