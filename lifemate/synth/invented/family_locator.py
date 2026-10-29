"""family_locator (invented for synthetic data): location sharing within the family and place alerts.
State: {members: [{id, name, relation, place, updated, battery}], alerts: [{id, member_id, location, event}], checkins: [{id, member_id}]}."""
from __future__ import annotations

from .base import App, read, write


class FamilyLocator(App):
    name = "family_locator"

    @read
    def list_members(self, **_):
        return {"ok": True, "members": [{k: v for k, v in m.items() if k in ("id", "name", "relation")} for m in self.state.get("members", [])]}

    @read
    def get_location(self, member_id=None, **_):
        m = self.find("members", member_id)
        if m is None:
            return self.noop(f"không tìm thấy member_id={member_id!r}")
        return {"ok": True, "member": dict(m)}

    @write
    def set_place_alert(self, member_id=None, location=None, event=None, **_):
        if self.find("members", member_id) is None:
            return self.noop(f"không tìm thấy member_id={member_id!r}")
        r = self.create("alerts", "geo", member_id=member_id, location=location, event=event)
        return {"ok": True, "alert": r["item"]}

    @write
    def request_checkin(self, member_id=None, **_):
        if self.find("members", member_id) is None:
            return self.noop(f"không tìm thấy member_id={member_id!r}")
        r = self.create("checkins", "chk", member_id=member_id, status="sent")
        return {"ok": True, "checkin": r["item"]}
