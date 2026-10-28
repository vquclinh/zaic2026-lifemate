"""hotel_booking (invented for synthetic data): one method per tool of the app.
State: {hotels: [{id, name, city, area, price_per_night, rating, rooms_left}], reservations: [{id, hotel_id, check_in, nights, rooms, total, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class HotelBooking(App):
    name = "hotel_booking"

    @read
    def search_hotels(self, city=None, max_price=None, **_):
        q = _fold(city)
        out = [h for h in self.state.get("hotels", []) if q in _fold(h.get("city")) or q in _fold(h.get("area"))]
        if isinstance(max_price, int) and not isinstance(max_price, bool):
            out = [h for h in out if h.get("price_per_night", 0) <= max_price]
        return {"ok": True, "hotels": [dict(h) for h in out]}

    @read
    def my_reservations(self, **_):
        return self.read("reservations")

    @write
    def book(self, hotel_id=None, check_in=None, nights=None, rooms=None, **_):
        h = self.find("hotels", hotel_id)
        if h is None:
            return self.noop(f"không tìm thấy hotel_id={hotel_id!r}")
        rooms = rooms or 1
        if h.get("rooms_left", rooms) < rooms:
            return self.noop(f"khách sạn chỉ còn {h.get('rooms_left')} phòng")
        h["rooms_left"] = h.get("rooms_left", rooms) - rooms
        r = self.create("reservations", "rsv", hotel_id=h["id"], check_in=check_in, nights=nights, rooms=rooms,
                        total=h.get("price_per_night", 0) * nights * rooms, status="confirmed")
        return {"ok": True, "reservation": r["item"]}

    @write
    def cancel(self, reservation_id=None, **_):
        r = self.find("reservations", reservation_id)
        if r is None:
            return self.noop(f"không tìm thấy reservation_id={reservation_id!r}")
        if r.get("status") == "cancelled":
            return self.noop("đặt phòng đã huỷ trước đó")
        r["status"] = "cancelled"
        h = self.find("hotels", r.get("hotel_id"))
        if h is not None and "rooms_left" in h:
            h["rooms_left"] += r.get("rooms", 1)
        return {"ok": True, "reservation": r}
