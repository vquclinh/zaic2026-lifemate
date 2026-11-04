"""water_purifier (invented for synthetic data, round 4, held out): connected water purifiers (hot/cold modes, child lock,
filter cartridges and their replacement).
State: {devices: [{id, name, room, mode, hot_temp, child_lock, filters: [{name, life_percent}]}],
requests: [{id, device_id, filters, date, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write

MODES = ("normal", "hot", "cold", "eco")


class WaterPurifier(App):
    name = "water_purifier"

    @read
    def get_status(self, **_):
        return {"ok": True, "devices": [dict(d) for d in self.state.get("devices", [])]}

    @write
    def set_mode(self, device_id=None, mode=None, hot_temp=None, **_):
        d = self.find("devices", device_id)
        if d is None:
            return self.noop(f"không tìm thấy device_id={device_id!r}")
        if hot_temp is not None and mode not in ("hot", None) and d.get("mode") != "hot":
            return self.noop("chỉ chỉnh nhiệt độ ở chế độ nước nóng")
        if mode:
            d["mode"] = mode
        if hot_temp is not None:
            d["hot_temp"] = hot_temp
        return {"ok": True, "device": d}

    @write
    def set_child_lock(self, device_id=None, enabled=None, **_):
        d = self.find("devices", device_id)
        if d is None:
            return self.noop(f"không tìm thấy device_id={device_id!r}")
        d["child_lock"] = bool(enabled)
        return {"ok": True, "device": d}

    @write
    def request_filter_change(self, device_id=None, filters=None, date=None, **_):
        """filters: names from the device's filters (matched without case/diacritics); none = every filter under 20%"""
        d = self.find("devices", device_id)
        if d is None:
            return self.noop(f"không tìm thấy device_id={device_id!r}")
        names = [f.get("name") for f in d.get("filters", [])]
        by_fold = {_fold(n): n for n in names}
        picked = []
        for f in filters or []:
            n = by_fold.get(_fold(f))
            if n is None:
                return self.noop(f"máy không có lõi {f!r}; các lõi: {', '.join(names)}")
            if n not in picked:
                picked.append(n)
        if not picked:
            picked = [f.get("name") for f in d.get("filters", []) if (f.get("life_percent") or 0) < 20]
        if not picked:
            return self.noop("chưa có lõi nào cần thay")
        r = self.create("requests", "wfr", device_id=d["id"], filters=[n for n in names if n in picked], date=date, status="scheduled")
        return {"ok": True, "request": r["item"]}
