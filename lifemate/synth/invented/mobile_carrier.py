"""mobile_carrier (invented for synthetic data): the user's mobile plan, data packages and subscriptions.
State: {account: {phone, main_balance, data_left_mb, minutes_left}, packages: [{id, code, name, type, price, data_gb, days}],
subscriptions: [{id, package_id, code, status, auto_renew}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class MobileCarrier(App):
    name = "mobile_carrier"

    @read
    def get_account(self, **_):
        subs = [dict(s) for s in self.state.get("subscriptions", []) if s.get("status") == "active"]
        return {"ok": True, "account": dict(self.state.get("account", {})), "subscriptions": subs}

    @read
    def list_packages(self, type=None, **_):
        q = _fold(type or "")
        return {"ok": True, "packages": [dict(p) for p in self.state.get("packages", []) if not q or _fold(p.get("type")) == q]}

    @write
    def register_package(self, package_id=None, auto_renew=None, **_):
        p = self.find("packages", package_id)
        if p is None:
            return self.noop(f"không tìm thấy package_id={package_id!r}")
        acc = self.state.setdefault("account", {})
        if acc.get("main_balance", 0) < p.get("price", 0):
            return self.noop("tài khoản chính không đủ tiền")
        if any(s.get("package_id") == p["id"] and s.get("status") == "active" for s in self.state.get("subscriptions", [])):
            return self.noop("gói này đang dùng rồi")
        acc["main_balance"] = acc.get("main_balance", 0) - p.get("price", 0)
        if p.get("data_gb"):
            acc["data_left_mb"] = acc.get("data_left_mb", 0) + int(p["data_gb"] * 1024)
        r = self.create("subscriptions", "sub", package_id=p["id"], code=p.get("code"), status="active",
                        auto_renew=True if auto_renew is None else auto_renew)
        return {"ok": True, "subscription": r["item"], "main_balance": acc["main_balance"]}

    @write
    def cancel_package(self, subscription_id=None, **_):
        s = self.find("subscriptions", subscription_id)
        if s is None:
            return self.noop(f"không tìm thấy subscription_id={subscription_id!r}")
        if s.get("status") != "active":
            return self.noop("gói đã huỷ trước đó")
        s["status"] = "cancelled"
        s["auto_renew"] = False
        return {"ok": True, "subscription": s}
