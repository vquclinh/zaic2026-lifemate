"""home_delivery (invented for synthetic data): gas and bottled water delivered home.
State: {products: [{id, name, type, price}], orders: [{id, product_id, quantity, delivery_time, total, status}]}."""
from __future__ import annotations

from .base import App, read, write


class HomeDelivery(App):
    name = "home_delivery"

    @read
    def list_products(self, type=None, **_):
        return self.read("products", eq={"type": type})

    @read
    def list_orders(self, **_):
        return self.read("orders")

    @write
    def order(self, product_id=None, quantity=None, delivery_time=None, **_):
        p = self.find("products", product_id)
        if p is None:
            return self.noop(f"không tìm thấy product_id={product_id!r}")
        r = self.create("orders", "dlv", product_id=p["id"], quantity=quantity, delivery_time=delivery_time,
                        total=p.get("price", 0) * quantity, status="placed")
        return {"ok": True, "order": r["item"]}

    @write
    def cancel_order(self, order_id=None, **_):
        o = self.find("orders", order_id)
        if o is None:
            return self.noop(f"không tìm thấy order_id={order_id!r}")
        if o.get("status") != "placed":
            return self.noop(f"đơn đang ở trạng thái {o.get('status')}")
        o["status"] = "cancelled"
        return {"ok": True, "order": o}
