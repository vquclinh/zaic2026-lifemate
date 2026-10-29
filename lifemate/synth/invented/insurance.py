"""insurance (invented for synthetic data): the user's insurance policies, renewals and claims.
State: {policies: [{id, type, name, insured, plate, expires, premium, status}], claims: [{id, policy_id, incident_date, amount,
note, status}]}."""
from __future__ import annotations

from datetime import date as _date

from .base import App, read, write


class Insurance(App):
    name = "insurance"

    @read
    def list_policies(self, type=None, **_):
        return self.read("policies", eq={"type": type})

    @write
    def renew_policy(self, policy_id=None, years=None, **_):
        p = self.find("policies", policy_id)
        if p is None:
            return self.noop(f"không tìm thấy policy_id={policy_id!r}")
        years = years or 1
        end = _date.fromisoformat(str(p.get("expires")))
        p["expires"] = end.replace(year=end.year + years).isoformat() if not (end.month == 2 and end.day == 29) \
            else _date(end.year + years, 3, 1).isoformat()
        p["status"] = "active"
        return {"ok": True, "policy": p, "paid": p.get("premium", 0) * years}

    @write
    def file_claim(self, policy_id=None, incident_date=None, amount=None, description=None, **_):
        p = self.find("policies", policy_id)
        if p is None:
            return self.noop(f"không tìm thấy policy_id={policy_id!r}")
        if p.get("status") != "active":
            return self.noop("hợp đồng không còn hiệu lực")
        r = self.create("claims", "clm", policy_id=p["id"], incident_date=incident_date, amount=amount, note=description,
                        status="submitted")
        return {"ok": True, "claim": r["item"]}

    @read
    def list_claims(self, **_):
        return self.read("claims")
