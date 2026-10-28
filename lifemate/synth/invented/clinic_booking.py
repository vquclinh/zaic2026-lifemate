"""clinic_booking (invented for synthetic data): one method per tool of the app.
State: {doctors: [{id, name, specialty, clinic}], slots: [{doctor_id, start, booked}], appointments: [{id, doctor_id, start, status, note}]}."""
from __future__ import annotations

from .base import App, read, write


class ClinicBooking(App):
    name = "clinic_booking"

    @read
    def find_doctors(self, specialty=None, **_):
        return self.read("doctors", contains={("specialty", "name", "clinic"): specialty or ""})

    @read
    def available_slots(self, doctor_id=None, date=None, **_):
        out = [s for s in self.state.get("slots", []) if s.get("doctor_id") == doctor_id and not s.get("booked")
               and str(s.get("start", ""))[:10] == str(date)]
        return {"ok": True, "slots": [dict(s) for s in out]}

    @read
    def my_appointments(self, **_):
        return self.read("appointments")

    @write
    def book(self, doctor_id=None, start=None, note=None, **_):
        slot = next((s for s in self.state.get("slots", []) if s.get("doctor_id") == doctor_id
                     and str(s.get("start", ""))[:16] == str(start)[:16]), None)
        if slot is None:
            return self.noop("không có khung giờ đó, xem available_slots")
        if slot.get("booked"):
            return self.noop("khung giờ đã có người đặt")
        slot["booked"] = True
        r = self.create("appointments", "apt", doctor_id=doctor_id, start=slot["start"], status="booked", note=note)
        return {"ok": True, "appointment": r["item"]}

    @write
    def cancel(self, appointment_id=None, **_):
        a = self.find("appointments", appointment_id)
        if a is None:
            return self.noop(f"không tìm thấy appointment_id={appointment_id!r}")
        if a.get("status") == "cancelled":
            return self.noop("lịch khám đã huỷ trước đó")
        a["status"] = "cancelled"
        for s in self.state.get("slots", []):
            if s.get("doctor_id") == a.get("doctor_id") and s.get("start") == a.get("start"):
                s["booked"] = False
        return {"ok": True, "appointment": a}
