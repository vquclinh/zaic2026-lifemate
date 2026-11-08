"""court_booking (invented for synthetic data): booking sports courts by the hour (badminton, football, tennis, pickleball).
State: {courts: [{id, name, sport, area, price_per_hour}], slots: [{court_id, start, booked}],
bookings: [{id, court_id, start, hours, total, status}]}."""
from __future__ import annotations

from datetime import datetime, timedelta

from ..utils import _fold
from .base import App, read, write


class CourtBooking(App):
    name = "court_booking"

    @read
    def find_courts(self, sport=None, near=None, **_):
        n = _fold(near or "")
        out = [c for c in self.state.get("courts", []) if (not sport or c.get("sport") == sport)
               and (not n or n in _fold(c.get("area")) or n in _fold(c.get("name")))]
        return {"ok": True, "courts": [dict(c) for c in out]}

    @read
    def free_slots(self, court_id=None, date=None, **_):
        out = [s for s in self.state.get("slots", []) if s.get("court_id") == court_id and not s.get("booked")
               and str(s.get("start", ""))[:10] == str(date)]
        return {"ok": True, "slots": [dict(s) for s in out]}

    @write
    def book(self, court_id=None, start=None, hours=None, **_):
        c = self.find("courts", court_id)
        if c is None:
            return self.noop(f"không tìm thấy court_id={court_id!r}")
        t0 = datetime.fromisoformat(str(start))
        need = [(t0 + timedelta(hours=h)).isoformat() for h in range(hours)]
        slots = {s.get("start"): s for s in self.state.get("slots", []) if s.get("court_id") == court_id}
        if any(t not in slots or slots[t].get("booked") for t in need):
            return self.noop("sân không còn trống khung giờ này")
        for t in need:
            slots[t]["booked"] = True
        r = self.create("bookings", "crt", court_id=court_id, start=start, hours=hours, total=c.get("price_per_hour", 0) * hours, status="booked")
        return {"ok": True, "booking": r["item"]}

    @read
    def my_bookings(self, **_):
        return self.read("bookings")

    @write
    def cancel_booking(self, booking_id=None, **_):
        b = self.find("bookings", booking_id)
        if b is None:
            return self.noop(f"không tìm thấy booking_id={booking_id!r}")
        if b.get("status") == "cancelled":
            return self.noop("đã huỷ trước đó")
        b["status"] = "cancelled"
        t0 = datetime.fromisoformat(str(b.get("start")))
        free = {(t0 + timedelta(hours=h)).isoformat() for h in range(b.get("hours", 1))}
        for s in self.state.get("slots", []):
            if s.get("court_id") == b.get("court_id") and s.get("start") in free:
                s["booked"] = False
        return {"ok": True, "booking": b}
