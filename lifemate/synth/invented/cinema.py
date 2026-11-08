"""cinema (invented for synthetic data): films now showing, showtimes and tickets.
State: {movies: [{id, title, genre, minutes, age_rating}], showtimes: [{id, movie_id, cinema, start, format, seats_left, price}],
tickets: [{id, showtime_id, quantity, seat_type, total, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write

SEAT_PRICE = {"standard": 1.0, "vip": 1.3, "couple": 2.2}


class Cinema(App):
    name = "cinema"

    @read
    def now_showing(self, query=None, **_):
        return self.read("movies", contains={("title", "genre"): query or ""})

    @read
    def showtimes(self, movie_id=None, date=None, cinema=None, **_):
        q = _fold(cinema or "")
        out = [s for s in self.state.get("showtimes", []) if s.get("movie_id") == movie_id
               and (not date or str(s.get("start", ""))[:10] == str(date)) and (not q or q in _fold(s.get("cinema")))]
        return {"ok": True, "showtimes": [dict(s) for s in out]}

    @write
    def book(self, showtime_id=None, quantity=None, seat_type=None, **_):
        s = self.find("showtimes", showtime_id)
        if s is None:
            return self.noop(f"không tìm thấy showtime_id={showtime_id!r}")
        if s.get("seats_left", quantity) < quantity:
            return self.noop(f"suất chiếu chỉ còn {s.get('seats_left')} ghế")
        s["seats_left"] = s.get("seats_left", quantity) - quantity
        seat_type = seat_type or "standard"
        r = self.create("tickets", "tkt", showtime_id=s["id"], quantity=quantity, seat_type=seat_type,
                        total=int(s.get("price", 0) * SEAT_PRICE.get(seat_type, 1.0)) * quantity, status="paid")
        return {"ok": True, "ticket": r["item"]}

    @read
    def my_tickets(self, **_):
        return self.read("tickets")

    @write
    def cancel_ticket(self, ticket_id=None, **_):
        t = self.find("tickets", ticket_id)
        if t is None:
            return self.noop(f"không tìm thấy ticket_id={ticket_id!r}")
        if t.get("status") == "cancelled":
            return self.noop("vé đã huỷ trước đó")
        t["status"] = "cancelled"
        s = self.find("showtimes", t.get("showtime_id"))
        if s is not None and "seats_left" in s:
            s["seats_left"] += t.get("quantity", 0)
        return {"ok": True, "ticket": t}
