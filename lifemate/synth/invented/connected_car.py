"""connected_car (invented for synthetic data): the user's electric car (lock, climate, charging) and charging stations.
State: {car: {name, plate, battery_percent, range_km, locked, climate: {power, temperature}, charge_limit, charging},
chargers: [{id, name, address, distance_km, free_ports, power_kw}], reservations: [{id, charger_id, time, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class ConnectedCar(App):
    name = "connected_car"

    @read
    def get_status(self, **_):
        return {"ok": True, "car": dict(self.state.get("car", {}))}

    @write
    def set_lock(self, locked=None, **_):
        car = self.state.setdefault("car", {})
        if car.get("locked") == locked:
            return self.noop(f"xe đã {'khoá' if locked else 'mở khoá'} sẵn")
        car["locked"] = locked
        return {"ok": True, "car": car}

    @write
    def set_climate(self, power=None, temperature=None, **_):
        car = self.state.setdefault("car", {})
        climate = car.setdefault("climate", {})
        climate["power"] = power
        if temperature is not None:
            climate["temperature"] = temperature
        return {"ok": True, "climate": climate}

    @write
    def set_charge_limit(self, percent=None, **_):
        car = self.state.setdefault("car", {})
        car["charge_limit"] = percent
        return {"ok": True, "car": car}

    @read
    def find_chargers(self, near=None, **_):
        q = _fold(near or "")
        out = [c for c in self.state.get("chargers", []) if not q or q in _fold(c.get("name")) or q in _fold(c.get("address"))]
        return {"ok": True, "chargers": sorted((dict(c) for c in out), key=lambda c: c.get("distance_km", 0))}

    @write
    def reserve_charger(self, charger_id=None, time=None, **_):
        c = self.find("chargers", charger_id)
        if c is None:
            return self.noop(f"không tìm thấy charger_id={charger_id!r}")
        if c.get("free_ports", 1) <= 0:
            return self.noop("trạm đã hết cổng trống")
        c["free_ports"] = c.get("free_ports", 1) - 1
        r = self.create("reservations", "chg", charger_id=c["id"], time=time, status="reserved")
        return {"ok": True, "reservation": r["item"]}
