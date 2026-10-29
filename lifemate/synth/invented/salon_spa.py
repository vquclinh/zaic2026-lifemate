"""salon_spa (invented for synthetic data): hair salons, nail and spa shops: their services and appointments.
State: {salons: [{id, name, kind, area}], services: [{id, salon_id, name, price, minutes}],
appointments: [{id, salon_id, service_id, time, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class SalonSpa(App):
    name = "salon_spa"

    @read
    def search_salons(self, query=None, near=None, **_):
        q, n = _fold(query or ""), _fold(near or "")
        out = [s for s in self.state.get("salons", []) if (not q or q in _fold(s.get("name")) or q in _fold(s.get("kind")))
               and (not n or n in _fold(s.get("area")))]
        return {"ok": True, "salons": [dict(s) for s in out]}

    @read
    def list_services(self, salon_id=None, **_):
        return self.read("services", where={"salon_id": salon_id})

    @write
    def book(self, salon_id=None, service_id=None, time=None, **_):
        s = self.find("services", service_id)
        if s is None or s.get("salon_id") != salon_id:
            return self.noop(f"không tìm thấy service_id={service_id!r} ở salon_id={salon_id!r}")
        r = self.create("appointments", "sal", salon_id=salon_id, service_id=s["id"], time=time, status="booked")
        return {"ok": True, "appointment": r["item"]}

    @read
    def my_appointments(self, **_):
        return self.read("appointments")

    @write
    def cancel_appointment(self, appointment_id=None, **_):
        a = self.find("appointments", appointment_id)
        if a is None:
            return self.noop(f"không tìm thấy appointment_id={appointment_id!r}")
        if a.get("status") == "cancelled":
            return self.noop("lịch hẹn đã huỷ trước đó")
        a["status"] = "cancelled"
        return {"ok": True, "appointment": a}
