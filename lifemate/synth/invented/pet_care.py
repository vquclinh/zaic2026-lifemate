"""pet_care (invented for synthetic data): one method per tool of the app.
State: {pets: [{id, name, species, breed, age}], logs: [{id, pet_id, activity, note, time}], grooming: [{id, pet_id, time, service, status}]}."""
from __future__ import annotations

from .base import App, read, write


class PetCare(App):
    name = "pet_care"

    @read
    def list_pets(self, **_):
        return self.read("pets")

    @write
    def log_activity(self, pet_id=None, activity=None, note=None, **_):
        p = self.find("pets", pet_id)
        if p is None:
            return self.noop(f"không tìm thấy pet_id={pet_id!r}")
        r = self.create("logs", "plog", pet_id=p["id"], activity=activity, note=note, time=self.session.now)
        return {"ok": True, "log": r["item"]}

    @write
    def book_grooming(self, pet_id=None, time=None, service=None, **_):
        p = self.find("pets", pet_id)
        if p is None:
            return self.noop(f"không tìm thấy pet_id={pet_id!r}")
        r = self.create("grooming", "grm", pet_id=p["id"], time=time, service=service or "bath", status="booked")
        return {"ok": True, "grooming": r["item"]}
