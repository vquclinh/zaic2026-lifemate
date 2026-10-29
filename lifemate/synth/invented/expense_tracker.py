"""expense_tracker (invented for synthetic data): a personal income and spending book with monthly budgets.
State: {entries: [{id, type, amount, category, note, date}], budgets: [{id, category, month, amount}]}."""
from __future__ import annotations

from .base import App, read, write


class ExpenseTracker(App):
    name = "expense_tracker"

    def _today(self):
        return str(getattr(self.session, "now", "") or "")[:10]

    @write
    def add_entry(self, type=None, amount=None, category=None, note=None, date=None, **_):
        r = self.create("entries", "exp", type=type, amount=amount, category=category or "other", note=note, date=date or self._today())
        return {"ok": True, "entry": r["item"]}

    @read
    def list_entries(self, from_date=None, to_date=None, category=None, **_):
        return self.read("entries", eq={"category": category}, date_range=("date", from_date, to_date))

    @read
    def get_summary(self, month=None, **_):
        month = month or self._today()[:7]
        rows = [e for e in self.state.get("entries", []) if str(e.get("date", "")).startswith(month)]
        spent: dict = {}
        for e in rows:
            if e.get("type") == "expense":
                spent[e.get("category")] = spent.get(e.get("category"), 0) + e.get("amount", 0)
        budgets = {b.get("category"): b.get("amount") for b in self.state.get("budgets", []) if b.get("month") == month}
        return {"ok": True, "month": month, "income": sum(e.get("amount", 0) for e in rows if e.get("type") == "income"),
                "expense": sum(spent.values()), "by_category": spent, "budgets": budgets}

    @write
    def set_budget(self, category=None, amount=None, month=None, **_):
        month = month or self._today()[:7]
        for b in self.state.setdefault("budgets", []):
            if b.get("category") == category and b.get("month") == month:
                b["amount"] = amount
                return {"ok": True, "budget": b}
        r = self.create("budgets", "bud", category=category, month=month, amount=amount)
        return {"ok": True, "budget": r["item"]}

    @write
    def delete_entry(self, entry_id=None, **_):
        return App.delete(self, "entries", "entry_id", entry_id)
