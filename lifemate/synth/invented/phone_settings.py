"""phone_settings (invented for synthetic data): the phone's own settings (connections, sound, screen, battery).
State: {connectivity: {wifi, bluetooth, mobile_data, airplane, hotspot}, sound: {mode, volume}, display: {brightness, dark_mode},
battery: {level, saver}}."""
from __future__ import annotations

from .base import App, read, write


class PhoneSettings(App):
    name = "phone_settings"

    @read
    def get_status(self, **_):
        return {"ok": True, **{k: dict(v) for k, v in self.state.items() if isinstance(v, dict)}}

    @write
    def set_connectivity(self, feature=None, enabled=None, **_):
        conn = self.state.setdefault("connectivity", {})
        if conn.get(feature) == enabled:
            return self.noop(f"{feature} đã {'bật' if enabled else 'tắt'} sẵn")
        conn[feature] = enabled
        if feature == "airplane" and enabled:
            conn.update(wifi=False, bluetooth=False, mobile_data=False, hotspot=False)
        return {"ok": True, "connectivity": conn}

    @write
    def set_level(self, target=None, level=None, **_):
        group, key = ("sound", "volume") if target == "volume" else ("display", "brightness")
        part = self.state.setdefault(group, {})
        part[key] = level
        return {"ok": True, group: part}

    @write
    def set_sound_mode(self, mode=None, **_):
        sound = self.state.setdefault("sound", {})
        sound["mode"] = mode
        return {"ok": True, "sound": sound}

    @write
    def set_battery_saver(self, enabled=None, **_):
        battery = self.state.setdefault("battery", {})
        if battery.get("saver") == enabled:
            return self.noop(f"tiết kiệm pin đã {'bật' if enabled else 'tắt'} sẵn")
        battery["saver"] = enabled
        return {"ok": True, "battery": battery}
