"""school_portal (invented for synthetic data): electronic contact book of the user's children.
State: {children: [{id, name, class, school}], grades: [{child_id, subject, score, date}],
        timetable: [{child_id, date, periods}], messages: [{id, child_id, content, time}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class SchoolPortal(App):
    name = "school_portal"

    @read
    def list_children(self, **_):
        return self.read("children")

    @read
    def get_grades(self, child_id=None, subject=None, **_):
        q = _fold(subject or "")
        out = [g for g in self.state.get("grades", []) if g.get("child_id") == child_id and (not q or q in _fold(g.get("subject")))]
        return {"ok": True, "grades": [dict(g) for g in out]}

    @read
    def get_timetable(self, child_id=None, date=None, **_):
        out = [t for t in self.state.get("timetable", []) if t.get("child_id") == child_id and str(t.get("date")) == str(date)]
        return {"ok": True, "timetable": [dict(t) for t in out]}

    @write
    def message_teacher(self, child_id=None, content=None, **_):
        c = self.find("children", child_id)
        if c is None:
            return self.noop(f"không tìm thấy child_id={child_id!r}")
        r = self.create("messages", "msgt", child_id=c["id"], content=content, time=self.session.now)
        return {"ok": True, "message": r["item"]}
