"""toll_account (invented for synthetic data): an electronic toll (ETC) account shared by the user's vehicles.
State: {account: {balance, low_balance_alert}, vehicles: [{id, plate, type}], trips: [{id, vehicle_id, station, time, fee}],
topups: [{id, amount, source}]}."""
from __future__ import annotations

from .base import App, read, write


class TollAccount(App):
    name = "toll_account"

    @read
    def get_account(self, **_):
        return {"ok": True, "account": dict(self.state.get("account", {})), "vehicles": [dict(v) for v in self.state.get("vehicles", [])]}

    @read
    def list_trips(self, vehicle_id=None, from_date=None, **_):
        return self.read("trips", eq={"vehicle_id": vehicle_id}, date_range=("time", from_date, None))

    @write
    def topup(self, amount=None, source=None, **_):
        acc = self.state.setdefault("account", {})
        acc["balance"] = acc.get("balance", 0) + amount
        self.create("topups", "top", amount=amount, source=source)
        return {"ok": True, "balance": acc["balance"]}

    @write
    def set_low_balance_alert(self, threshold=None, **_):
        acc = self.state.setdefault("account", {})
        acc["low_balance_alert"] = threshold
        return {"ok": True, "account": acc}
