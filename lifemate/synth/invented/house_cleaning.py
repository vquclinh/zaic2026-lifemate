"""house_cleaning (invented for synthetic data): hourly home help (cleaning, cooking) and rating the helper.
State: {bookings: [{id, start, hours, service, note, helper, status, stars}]}."""
from __future__ import annotations

from .base import App, read, write


class HouseCleaning(App):
    name = "house_cleaning"

    @write
    def book(self, start=None, hours=None, service=None, note=None, **_):
        r = self.create("bookings", "hc", start=start, hours=hours, service=service or "cleaning", note=note, status="booked")
        return {"ok": True, "booking": r["item"]}

    @read
    def my_bookings(self, **_):
        return self.read("bookings")

    @write
    def cancel(self, booking_id=None, **_):
        b = self.find("bookings", booking_id)
        if b is None:
            return self.noop(f"không tìm thấy booking_id={booking_id!r}")
        if b.get("status") != "booked":
            return self.noop("chỉ huỷ được lịch chưa làm")
        b["status"] = "cancelled"
        return {"ok": True, "booking": b}

    @write
    def rate_helper(self, booking_id=None, stars=None, **_):
        b = self.find("bookings", booking_id)
        if b is None:
            return self.noop(f"không tìm thấy booking_id={booking_id!r}")
        if b.get("status") != "done":
            return self.noop("chỉ đánh giá được lịch đã làm xong")
        b["stars"] = stars
        return {"ok": True, "booking": b}
