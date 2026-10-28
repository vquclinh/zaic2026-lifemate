"""table_booking (invented for synthetic data): one method per tool of the app.
State: {restaurants: [{id, name, cuisine, area, address}], reservations: [{id, restaurant_id, time, people, note, status}]}."""
from __future__ import annotations

from .base import App, read, write


class TableBooking(App):
    name = "table_booking"

    @read
    def search(self, query=None, near=None, **_):
        res = self.read("restaurants", contains={("name", "cuisine"): query or "", ("area", "address"): near or ""})
        return res

    @read
    def list_reservations(self, **_):
        return self.read("reservations")

    @write
    def reserve(self, restaurant_id=None, time=None, people=None, note=None, **_):
        r = self.find("restaurants", restaurant_id)
        if r is None:
            return self.noop(f"không tìm thấy restaurant_id={restaurant_id!r}")
        res = self.create("reservations", "tbl", restaurant_id=r["id"], time=time, people=people, note=note, status="confirmed")
        return {"ok": True, "reservation": res["item"]}

    @write
    def cancel(self, reservation_id=None, **_):
        r = self.find("reservations", reservation_id)
        if r is None:
            return self.noop(f"không tìm thấy reservation_id={reservation_id!r}")
        if r.get("status") == "cancelled":
            return self.noop("đặt bàn đã huỷ trước đó")
        r["status"] = "cancelled"
        return {"ok": True, "reservation": r}
