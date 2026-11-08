"""sports (invented for synthetic data): one method per tool of the app.
State: {matches: [{id, league, home, away, date, time, status, score}], followed: [team], alerts: [{id, match_id}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class Sports(App):
    name = "sports"

    @read
    def get_matches(self, team=None, date=None, **_):
        q = _fold(team or "")
        out = [m for m in self.state.get("matches", [])
               if (not q or q in _fold(m.get("home")) or q in _fold(m.get("away"))) and (not date or str(m.get("date")) == str(date))]
        return {"ok": True, "matches": [dict(m) for m in out]}

    @write
    def follow_team(self, team=None, **_):
        followed = self.state.setdefault("followed", [])
        if any(_fold(t) == _fold(team) for t in followed):
            return self.noop(f"đã theo dõi {team} rồi")
        followed.append(team)
        return {"ok": True, "followed": list(followed)}

    @write
    def set_match_alert(self, match_id=None, **_):
        m = self.find("matches", match_id)
        if m is None:
            return self.noop(f"không tìm thấy match_id={match_id!r}")
        r = self.create("alerts", "malert", match_id=m["id"])
        return {"ok": True, "alert": r["item"]}
