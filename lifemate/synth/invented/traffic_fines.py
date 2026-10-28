"""traffic_fines (invented for synthetic data): one method per tool of the app.
State: {vehicles: [{id, plate, type}], fines: [{id, plate, violation, amount, date, location, status}], payments: []}."""
from __future__ import annotations

from .base import App, read, write


def _plate(s):
    return "".join(ch for ch in str(s or "").upper() if ch.isalnum())


class TrafficFines(App):
    name = "traffic_fines"

    @read
    def list_vehicles(self, **_):
        return self.read("vehicles")

    @read
    def check_fines(self, plate=None, **_):
        p = _plate(plate)
        return {"ok": True, "fines": [dict(f) for f in self.state.get("fines", []) if _plate(f.get("plate")) == p]}

    @write
    def pay_fine(self, fine_id=None, method=None, **_):
        f = self.find("fines", fine_id)
        if f is None:
            return self.noop(f"không tìm thấy fine_id={fine_id!r}")
        if f.get("status") == "paid":
            return self.noop("khoản phạt đã nộp")
        f["status"] = "paid"
        r = self.create("payments", "pay", fine_id=f["id"], amount=f.get("amount"), method=method)
        return {"ok": True, "payment": r["item"], "fine": f}
