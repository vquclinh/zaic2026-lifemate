"""laundry (invented for synthetic data): one method per tool of the app.
State: {orders: [{id, pickup_time, bags, service, status}]}."""
from __future__ import annotations

from .base import App, read, write

PRICE = {"wash_fold": 60000, "dry_clean": 120000, "iron": 40000}


class Laundry(App):
    name = "laundry"

    @read
    def list_orders(self, **_):
        return self.read("orders")

    @write
    def schedule_pickup(self, pickup_time=None, bags=None, service=None, **_):
        service = service or "wash_fold"
        r = self.create("orders", "ldr", pickup_time=pickup_time, bags=bags, service=service,
                        estimate=PRICE.get(service, 60000) * bags, status="scheduled")
        return {"ok": True, "order": r["item"]}

    @write
    def cancel_order(self, order_id=None, **_):
        o = self.find("orders", order_id)
        if o is None:
            return self.noop(f"không tìm thấy order_id={order_id!r}")
        if o.get("status") != "scheduled":
            return self.noop(f"đơn đang ở trạng thái {o.get('status')}, không huỷ được")
        o["status"] = "cancelled"
        return {"ok": True, "order": o}
