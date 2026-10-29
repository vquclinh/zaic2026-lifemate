"""parental_control (invented for synthetic data): the children's devices: screen time, internet pause, blocked apps.
State: {devices: [{id, name, owner, daily_limit_min, paused_minutes, blocked_apps}], usage: [{device_id, date, minutes, top_apps}]}."""
from __future__ import annotations

from .base import App, read, write


class ParentalControl(App):
    name = "parental_control"

    @read
    def list_devices(self, **_):
        return self.read("devices")

    @read
    def get_usage(self, device_id=None, date=None, **_):
        return self.read("usage", eq={"device_id": device_id, "date": date})

    @write
    def set_daily_limit(self, device_id=None, minutes=None, **_):
        return self.patch("devices", "device_id", device_id, daily_limit_min=minutes)

    @write
    def pause_internet(self, device_id=None, minutes=None, **_):
        return self.patch("devices", "device_id", device_id, paused_minutes=minutes)

    @write
    def block_app(self, device_id=None, app_name=None, **_):
        d = self.find("devices", device_id)
        if d is None:
            return self.noop(f"không tìm thấy device_id={device_id!r}")
        blocked = d.setdefault("blocked_apps", [])
        if any(a.lower() == str(app_name).lower() for a in blocked):
            return self.noop(f"{app_name} đã bị chặn")
        blocked.append(app_name)
        return {"ok": True, "device": d}
