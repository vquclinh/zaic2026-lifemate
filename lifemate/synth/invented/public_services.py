"""public_services (invented for synthetic data): administrative procedures, appointments at the one-stop office and
the status of submitted applications.
State: {procedures: [{id, name, agency, fee, days}], appointments: [{id, procedure_id, date, session, status}],
applications: [{id, procedure_id, submitted, status, ready_date}]}."""
from __future__ import annotations

from .base import App, read, write


class PublicServices(App):
    name = "public_services"

    @read
    def search_procedures(self, query=None, **_):
        return self.read("procedures", contains={("name", "agency"): query or ""})

    @write
    def book_appointment(self, procedure_id=None, date=None, session=None, **_):
        p = self.find("procedures", procedure_id)
        if p is None:
            return self.noop(f"không tìm thấy procedure_id={procedure_id!r}")
        r = self.create("appointments", "apt", procedure_id=p["id"], date=date, session=session or "morning", status="booked")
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

    @read
    def list_applications(self, **_):
        names = {p["id"]: p.get("name") for p in self.state.get("procedures", [])}
        return {"ok": True, "applications": [{**a, "procedure": names.get(a.get("procedure_id"))} for a in self.state.get("applications", [])]}
