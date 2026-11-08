"""swimming_pool (invented for synthetic data, round 4, held out): swimming sessions and classes at public pools.
State: {sessions: [{id, pool, address, date, start, end, kind, slots_left, price}], bookings: [{id, session_id, pool, start,
people, total, status}], membership: {sessions_left, expires}}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class SwimmingPool(App):
    name = "swimming_pool"

    @read
    def list_sessions(self, pool=None, date=None, kind=None, **_):
        q = _fold(pool or "")
        out = [s for s in self.state.get("sessions", []) if (not q or q in _fold(s.get("pool")) or q in _fold(s.get("address")))
               and (not date or s.get("date") == date) and (not kind or s.get("kind") == kind)]
        return {"ok": True, "sessions": [dict(s) for s in out]}

    @write
    def book(self, session_id=None, people=None, **_):
        s = self.find("sessions", session_id)
        if s is None:
            return self.noop(f"không tìm thấy session_id={session_id!r}")
        people = people or 1
        if s.get("slots_left", 0) < people:
            return self.noop(f"ca bơi chỉ còn {s.get('slots_left', 0)} chỗ")
        s["slots_left"] -= people
        r = self.create("bookings", "swb", session_id=s["id"], pool=s.get("pool"), start=s.get("start"), people=people,
                        total=s.get("price", 0) * people, status="booked")
        return {"ok": True, "booking": r["item"]}

    @read
    def my_bookings(self, **_):
        return self.read("bookings")

    @write
    def cancel_booking(self, booking_id=None, **_):
        b = self.find("bookings", booking_id)
        if b is None:
            return self.noop(f"không tìm thấy booking_id={booking_id!r}")
        if b.get("status") != "booked":
            return self.noop("lượt đặt đã huỷ trước đó")
        b["status"] = "cancelled"
        s = self.find("sessions", b.get("session_id"))
        if s is not None:
            s["slots_left"] = s.get("slots_left", 0) + b.get("people", 1)
        return {"ok": True, "booking": b}

    @read
    def get_membership(self, **_):
        return {"ok": True, "membership": dict(self.state.get("membership") or {})}
