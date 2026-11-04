"""ev_charging (invented for synthetic data, round 4, held out): public charging stations for electric cars and scooters.
State: {chargers: [{id, station, address, connector, power_kw, price_per_kwh, status}],
sessions: [{id, charger_id, station, start, target_percent, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class EvCharging(App):
    name = "ev_charging"

    @read
    def find_chargers(self, near=None, connector=None, **_):
        q = _fold(near or "")
        out = [c for c in self.state.get("chargers", []) if (not connector or c.get("connector") == connector)
               and (not q or q in _fold(c.get("station")) or q in _fold(c.get("address")))]
        return {"ok": True, "chargers": [dict(c) for c in out]}

    @write
    def reserve(self, charger_id=None, start=None, **_):
        c = self.find("chargers", charger_id)
        if c is None:
            return self.noop(f"không tìm thấy charger_id={charger_id!r}")
        if c.get("status") != "available":
            return self.noop("trụ sạc đang bận, chọn trụ khác")
        c["status"] = "reserved"
        r = self.create("sessions", "evs", charger_id=c["id"], station=c.get("station"), start=start, status="reserved")
        return {"ok": True, "session": r["item"]}

    @write
    def start_charging(self, charger_id=None, target_percent=None, **_):
        c = self.find("chargers", charger_id)
        if c is None:
            return self.noop(f"không tìm thấy charger_id={charger_id!r}")
        mine = next((s for s in self.state.get("sessions", []) if s.get("charger_id") == charger_id and s.get("status") == "reserved"), None)
        if c.get("status") != "available" and mine is None:
            return self.noop("trụ sạc đang bận, chọn trụ khác")
        c["status"] = "in_use"
        if mine is not None:
            mine.update(status="charging", target_percent=target_percent or 100)
            return {"ok": True, "session": mine}
        r = self.create("sessions", "evs", charger_id=c["id"], station=c.get("station"), start=self.session.now,
                        target_percent=target_percent or 100, status="charging")
        return {"ok": True, "session": r["item"]}

    @read
    def my_sessions(self, **_):
        return self.read("sessions")

    @write
    def cancel(self, session_id=None, **_):
        s = self.find("sessions", session_id)
        if s is None:
            return self.noop(f"không tìm thấy session_id={session_id!r}")
        if s.get("status") != "reserved":
            return self.noop("chỉ huỷ được lượt đang giữ chỗ")
        s["status"] = "cancelled"
        c = self.find("chargers", s.get("charger_id"))
        if c is not None and c.get("status") == "reserved":
            c["status"] = "available"
        return {"ok": True, "session": s}
