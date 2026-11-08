"""power_outage (invented for synthetic data): the power company's planned outage schedule and area notifications.
State: {outages: [{area, district, date, start, end, reason}], subscriptions: [{id, area}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class PowerOutage(App):
    name = "power_outage"

    @read
    def get_outages(self, area=None, date=None, **_):
        q = _fold(area or "")
        out = [o for o in self.state.get("outages", []) if (not q or q in _fold(o.get("area")) or q in _fold(o.get("district")))
               and (not date or o.get("date") == date)]
        return {"ok": True, "outages": [dict(o) for o in out]}

    @write
    def subscribe_area(self, area=None, **_):
        if any(_fold(s.get("area")) == _fold(area) for s in self.state.get("subscriptions", [])):
            return self.noop("đã đăng ký nhận thông báo khu vực này")
        r = self.create("subscriptions", "sub", area=area)
        return {"ok": True, "subscription": r["item"]}
