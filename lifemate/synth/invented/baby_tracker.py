"""baby_tracker (invented for synthetic data): a baby's feeding, sleep and diaper log.
State: {babies: [{id, name, birth_date}], feedings: [{id, baby_id, kind, amount_ml, time}], sleeps: [{id, baby_id, start, end}],
diapers: [{id, baby_id, kind, time}]}."""
from __future__ import annotations

from .base import App, read, write


class BabyTracker(App):
    name = "baby_tracker"

    def _now(self):
        return str(getattr(self.session, "now", "") or "")

    def _baby(self, baby_id):
        return self.find("babies", baby_id)

    @read
    def list_babies(self, **_):
        return self.read("babies")

    @write
    def log_feeding(self, baby_id=None, kind=None, amount_ml=None, time=None, **_):
        if self._baby(baby_id) is None:
            return self.noop(f"không tìm thấy baby_id={baby_id!r}")
        r = self.create("feedings", "fd", baby_id=baby_id, kind=kind, amount_ml=amount_ml, time=time or self._now())
        return {"ok": True, "feeding": r["item"]}

    @write
    def log_sleep(self, baby_id=None, start=None, end=None, **_):
        if self._baby(baby_id) is None:
            return self.noop(f"không tìm thấy baby_id={baby_id!r}")
        if end is not None and str(end) <= str(start):
            return self.noop("giờ dậy phải sau giờ ngủ")
        r = self.create("sleeps", "slp", baby_id=baby_id, start=start, end=end)
        return {"ok": True, "sleep": r["item"]}

    @write
    def log_diaper(self, baby_id=None, kind=None, time=None, **_):
        if self._baby(baby_id) is None:
            return self.noop(f"không tìm thấy baby_id={baby_id!r}")
        r = self.create("diapers", "dpr", baby_id=baby_id, kind=kind, time=time or self._now())
        return {"ok": True, "diaper": r["item"]}

    @read
    def day_summary(self, baby_id=None, date=None, **_):
        if self._baby(baby_id) is None:
            return self.noop(f"không tìm thấy baby_id={baby_id!r}")
        date = str(date or self._now()[:10])

        def of(collection, field="time"):
            return [dict(x) for x in self.state.get(collection, []) if x.get("baby_id") == baby_id and str(x.get(field, ""))[:10] == date]
        feedings = of("feedings")
        return {"ok": True, "date": date, "feedings": feedings, "total_ml": sum(f.get("amount_ml") or 0 for f in feedings),
                "sleeps": of("sleeps", "start"), "diapers": of("diapers")}
