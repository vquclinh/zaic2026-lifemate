"""gym_classes (invented for synthetic data): group classes of the user's gym.
State: {classes: [{id, name, type, start, trainer, spots}], bookings: [{id, class_id, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class GymClasses(App):
    name = "gym_classes"

    @read
    def list_classes(self, date=None, type=None, **_):
        q = _fold(type or "")
        out = [c for c in self.state.get("classes", []) if (not date or str(c.get("start", ""))[:10] == str(date))
               and (not q or q in _fold(c.get("type")) or q in _fold(c.get("name")))]
        return {"ok": True, "classes": [dict(c) for c in out]}

    @read
    def my_bookings(self, **_):
        return self.read("bookings")

    @write
    def book_class(self, class_id=None, **_):
        c = self.find("classes", class_id)
        if c is None:
            return self.noop(f"không tìm thấy class_id={class_id!r}")
        if c.get("spots", 1) <= 0:
            return self.noop("lớp đã hết chỗ")
        if any(b.get("class_id") == c["id"] and b.get("status") == "booked" for b in self.state.get("bookings", [])):
            return self.noop("đã đặt lớp này rồi")
        c["spots"] = c.get("spots", 1) - 1
        r = self.create("bookings", "gbk", class_id=c["id"], status="booked")
        return {"ok": True, "booking": r["item"]}

    @write
    def cancel_booking(self, booking_id=None, **_):
        b = self.find("bookings", booking_id)
        if b is None:
            return self.noop(f"không tìm thấy booking_id={booking_id!r}")
        if b.get("status") == "cancelled":
            return self.noop("đã huỷ trước đó")
        b["status"] = "cancelled"
        c = self.find("classes", b.get("class_id"))
        if c is not None:
            c["spots"] = c.get("spots", 0) + 1
        return {"ok": True, "booking": b}
