"""car_rental (invented for synthetic data): one method per tool of the app.
State: {cars: [{id, model, seats, city, price_per_day, available}], rentals: [{id, car_id, from_date, days, total, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class CarRental(App):
    name = "car_rental"

    @read
    def search(self, city=None, seats=None, **_):
        out = [c for c in self.state.get("cars", []) if _fold(city) in _fold(c.get("city")) and c.get("available", True)]
        if isinstance(seats, int) and not isinstance(seats, bool):
            out = [c for c in out if c.get("seats", 0) >= seats]
        return {"ok": True, "cars": [dict(c) for c in out]}

    @read
    def my_rentals(self, **_):
        return self.read("rentals")

    @write
    def book(self, car_id=None, from_date=None, days=None, **_):
        c = self.find("cars", car_id)
        if c is None:
            return self.noop(f"không tìm thấy car_id={car_id!r}")
        if not c.get("available", True):
            return self.noop("xe đã có người thuê")
        c["available"] = False
        r = self.create("rentals", "rent", car_id=c["id"], from_date=from_date, days=days,
                        total=c.get("price_per_day", 0) * days, status="booked")
        return {"ok": True, "rental": r["item"]}

    @write
    def cancel(self, rental_id=None, **_):
        r = self.find("rentals", rental_id)
        if r is None:
            return self.noop(f"không tìm thấy rental_id={rental_id!r}")
        if r.get("status") == "cancelled":
            return self.noop("đã huỷ trước đó")
        r["status"] = "cancelled"
        c = self.find("cars", r.get("car_id"))
        if c is not None:
            c["available"] = True
        return {"ok": True, "rental": r}
