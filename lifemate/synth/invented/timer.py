"""timer (invented for synthetic data): countdown timers ("hẹn giờ 15 phút").
State: {timers: [{id, label, duration_seconds, ends_at, status}]}."""
from __future__ import annotations

from datetime import datetime, timedelta

from .base import App, read, write


class Timer(App):
    name = "timer"

    @write
    def start(self, minutes=None, seconds=None, label=None, **_):
        total = (minutes or 0) * 60 + (seconds or 0)
        if total <= 0:
            return self.noop("thời lượng phải lớn hơn 0")
        now = datetime.fromisoformat(str(self.session.now))
        r = self.create("timers", "tmr", label=label, duration_seconds=total,
                        ends_at=(now + timedelta(seconds=total)).isoformat(), status="running")
        return {"ok": True, "timer": r["item"]}

    @read
    def list(self, **_):
        return self.read("timers", where={"status": "running"})

    @write
    def cancel(self, timer_id=None, **_):
        t = self.find("timers", timer_id)
        if t is None:
            return self.noop(f"không tìm thấy timer_id={timer_id!r}")
        if t.get("status") != "running":
            return self.noop("hẹn giờ không còn chạy")
        t["status"] = "cancelled"
        return {"ok": True, "timer": t}
