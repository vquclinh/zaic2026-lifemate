"""vehicle_care (invented for synthetic data): service log and garage appointments for the user's motorbikes and cars.
State: {vehicles: [{id, name, plate, kind, odometer_km}], services: [{id, vehicle_id, type, date, odometer_km, cost}],
appointments: [{id, vehicle_id, type, time, status}]}."""
from __future__ import annotations

from .base import App, read, write


class VehicleCare(App):
    name = "vehicle_care"

    @read
    def list_vehicles(self, **_):
        return self.read("vehicles")

    @write
    def log_service(self, vehicle_id=None, type=None, odometer_km=None, cost=None, date=None, **_):
        v = self.find("vehicles", vehicle_id)
        if v is None:
            return self.noop(f"không tìm thấy vehicle_id={vehicle_id!r}")
        if odometer_km is not None and odometer_km > v.get("odometer_km", 0):
            v["odometer_km"] = odometer_km
        r = self.create("services", "svc", vehicle_id=vehicle_id, type=type, date=date or str(getattr(self.session, "now", ""))[:10],
                        odometer_km=odometer_km, cost=cost)
        return {"ok": True, "service": r["item"]}

    @read
    def service_history(self, vehicle_id=None, type=None, **_):
        return self.read("services", eq={"vehicle_id": vehicle_id, "type": type})

    @write
    def book_service(self, vehicle_id=None, type=None, time=None, **_):
        if self.find("vehicles", vehicle_id) is None:
            return self.noop(f"không tìm thấy vehicle_id={vehicle_id!r}")
        r = self.create("appointments", "gar", vehicle_id=vehicle_id, type=type, time=time, status="booked")
        return {"ok": True, "appointment": r["item"]}
