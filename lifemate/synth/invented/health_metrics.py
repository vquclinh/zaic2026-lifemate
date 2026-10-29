"""health_metrics (invented for synthetic data): home measurements (blood pressure, blood sugar, weight, heart rate,
temperature) and their history.
State: {measurements: [{id, type, value, value2, time}]}."""
from __future__ import annotations

from .base import App, read, write

UNITS = {"blood_pressure": "mmHg", "blood_sugar": "mmol/L", "weight": "kg", "heart_rate": "nhịp/phút", "temperature": "°C"}


class HealthMetrics(App):
    name = "health_metrics"

    @write
    def log(self, type=None, value=None, value2=None, time=None, **_):
        if type == "blood_pressure" and value2 is None:
            return self.noop("huyết áp cần cả số trên (value) và số dưới (value2)")
        r = self.create("measurements", "msr", type=type, value=value, value2=value2, unit=UNITS.get(type),
                        time=time or str(getattr(self.session, "now", "") or ""))
        return {"ok": True, "measurement": r["item"]}

    @read
    def history(self, type=None, from_date=None, **_):
        return self.read("measurements", eq={"type": type}, date_range=("time", from_date, None))
