"""school_bus (invented for synthetic data, round 4, held out): the school bus service of the user's children (trips,
absences, pick-up stops, where the bus is now).
State: {children: [{id, name, school, stop_id}], stops: [{id, name, address}],
trips: [{id, child_id, child, date, direction, time, status, eta_minutes}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class SchoolBus(App):
    name = "school_bus"

    @read
    def list_children(self, **_):
        return self.read("children")

    @read
    def list_trips(self, child_id=None, date=None, **_):
        return self.read("trips", eq={"child_id": child_id, "date": date}, drop=("eta_minutes",))

    @write
    def report_absence(self, trip_id=None, reason=None, **_):
        t = self.find("trips", trip_id)
        if t is None:
            return self.noop(f"không tìm thấy trip_id={trip_id!r}")
        if t.get("status") != "scheduled":
            return self.noop("chuyến này đã chạy hoặc đã báo nghỉ")
        t["status"] = "absent"
        if reason:
            t["reason"] = reason
        return {"ok": True, "trip": {k: v for k, v in t.items() if k != "eta_minutes"}}

    @read
    def list_stops(self, near=None, **_):
        q = _fold(near or "")
        return {"ok": True, "stops": [dict(s) for s in self.state.get("stops", [])
                                      if not q or q in _fold(s.get("name")) or q in _fold(s.get("address"))]}

    @write
    def change_stop(self, child_id=None, stop_id=None, **_):
        c = self.find("children", child_id)
        if c is None:
            return self.noop(f"không tìm thấy child_id={child_id!r}")
        if self.find("stops", stop_id) is None:
            return self.noop(f"không tìm thấy stop_id={stop_id!r}")
        if c.get("stop_id") == stop_id:
            return self.noop("bé đã đón ở điểm này rồi")
        c["stop_id"] = stop_id
        return {"ok": True, "child": c}

    @read
    def track_bus(self, trip_id=None, **_):
        t = self.find("trips", trip_id)
        if t is None:
            return {"ok": True, "done": False, "message": f"không tìm thấy trip_id={trip_id!r}"}
        return {"ok": True, "trip_id": t["id"], "status": t.get("status"), "eta_minutes": t.get("eta_minutes")}
