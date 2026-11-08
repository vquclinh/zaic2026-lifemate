"""savings_goals (invented for synthetic data, round 4, held out): goal-based savings jars funded from a wallet balance.
State: {wallet_balance, goals: [{id, name, target, saved, deadline, auto: {amount, day} | null}]}."""
from __future__ import annotations

from .base import App, read, write


class SavingsGoals(App):
    name = "savings_goals"

    @read
    def list_goals(self, **_):
        return {"ok": True, "wallet_balance": self.state.get("wallet_balance", 0),
                "goals": [dict(g) for g in self.state.get("goals", [])]}

    @write
    def create_goal(self, name=None, target=None, deadline=None, **_):
        r = self.create("goals", "goal", name=name, target=target, saved=0, deadline=deadline, auto=None)
        return {"ok": True, "goal": r["item"]}

    @write
    def deposit(self, goal_id=None, amount=None, **_):
        g = self.find("goals", goal_id)
        if g is None:
            return self.noop(f"không tìm thấy goal_id={goal_id!r}")
        if self.state.get("wallet_balance", 0) < amount:
            return self.noop("số dư ví không đủ")
        self.state["wallet_balance"] -= amount
        g["saved"] = g.get("saved", 0) + amount
        return {"ok": True, "goal": g, "wallet_balance": self.state["wallet_balance"]}

    @write
    def withdraw(self, goal_id=None, amount=None, **_):
        g = self.find("goals", goal_id)
        if g is None:
            return self.noop(f"không tìm thấy goal_id={goal_id!r}")
        if g.get("saved", 0) < amount:
            return self.noop(f"hũ chỉ có {g.get('saved', 0)} đồng")
        g["saved"] -= amount
        self.state["wallet_balance"] = self.state.get("wallet_balance", 0) + amount
        return {"ok": True, "goal": g, "wallet_balance": self.state["wallet_balance"]}

    @write
    def set_auto_save(self, goal_id=None, amount=None, day=None, **_):
        g = self.find("goals", goal_id)
        if g is None:
            return self.noop(f"không tìm thấy goal_id={goal_id!r}")
        g["auto"] = {"amount": amount, "day": day}
        return {"ok": True, "goal": g}
