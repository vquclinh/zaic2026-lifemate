"""air_quality (invented for synthetic data): read-only information app.
State: {readings: [{location, aqi, level, pm25, updated}], forecast: [{location, date, aqi, level}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read


class AirQuality(App):
    name = "air_quality"

    @read
    def get_aqi(self, location=None, **_):
        q = _fold(location or "")
        out = [r for r in self.state.get("readings", []) if not q or q in _fold(r.get("location")) or _fold(r.get("location")) in q]
        return {"ok": True, "readings": [dict(r) for r in out]}

    @read
    def get_forecast(self, location=None, date=None, **_):
        q = _fold(location or "")
        out = [r for r in self.state.get("forecast", []) if (not q or q in _fold(r.get("location")))
               and (not date or str(r.get("date")) == str(date))]
        return {"ok": True, "forecast": [dict(r) for r in out]}
