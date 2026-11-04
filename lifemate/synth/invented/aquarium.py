"""aquarium (invented for synthetic data, round 4, held out): smart fish tanks (light, heater, automatic feeder).
State: {tanks: [{id, name, room, temperature, target_temp, light, feeder: {portions_left, times}}]}."""
from __future__ import annotations

from .base import App, read, write


class Aquarium(App):
    name = "aquarium"

    @read
    def get_status(self, **_):
        return {"ok": True, "tanks": [dict(t) for t in self.state.get("tanks", [])]}

    @write
    def set_light(self, tank_id=None, power=None, **_):
        t = self.find("tanks", tank_id)
        if t is None:
            return self.noop(f"không tìm thấy tank_id={tank_id!r}")
        t["light"] = power
        return {"ok": True, "tank": t}

    @write
    def set_temperature(self, tank_id=None, target_temp=None, **_):
        t = self.find("tanks", tank_id)
        if t is None:
            return self.noop(f"không tìm thấy tank_id={tank_id!r}")
        t["target_temp"] = target_temp
        return {"ok": True, "tank": t}

    @write
    def feed_now(self, tank_id=None, portions=None, **_):
        t = self.find("tanks", tank_id)
        if t is None:
            return self.noop(f"không tìm thấy tank_id={tank_id!r}")
        portions = portions or 1
        feeder = t.setdefault("feeder", {})
        if feeder.get("portions_left", 0) < portions:
            return self.noop(f"máy cho ăn chỉ còn {feeder.get('portions_left', 0)} phần")
        feeder["portions_left"] -= portions
        return {"ok": True, "tank": t}

    @write
    def set_feeding_times(self, tank_id=None, times=None, **_):
        t = self.find("tanks", tank_id)
        if t is None:
            return self.noop(f"không tìm thấy tank_id={tank_id!r}")
        t.setdefault("feeder", {})["times"] = sorted(set(times or []))
        return {"ok": True, "tank": t}
