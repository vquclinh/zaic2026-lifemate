"""pharmacy (invented for synthetic data): an online pharmacy (over-the-counter products, home delivery).
State: {products: [{id, name, kind, unit, price, stock}], orders: [{id, items: [{product_id, quantity}], delivery, total, status}]}."""
from __future__ import annotations

from .base import App, read, write


class Pharmacy(App):
    name = "pharmacy"

    @read
    def search(self, query=None, **_):
        return self.read("products", contains={("name", "kind"): query or ""})

    @write
    def place_order(self, items=None, delivery=None, **_):
        lines, total = [], 0
        for it in items or []:
            p = self.find("products", (it or {}).get("product_id"))
            if p is None:
                return self.noop(f"không tìm thấy product_id={(it or {}).get('product_id')!r}")
            qty = (it or {}).get("quantity") or 1
            if p.get("stock", qty) < qty:
                return self.noop(f"{p.get('name')} chỉ còn {p.get('stock')} {p.get('unit', '')}".strip())
            lines.append((p, qty))
        if not lines:
            return self.noop("đơn chưa có sản phẩm")
        for p, qty in lines:
            if "stock" in p:
                p["stock"] -= qty
            total += p.get("price", 0) * qty
        r = self.create("orders", "rx", items=[{"product_id": p["id"], "quantity": q} for p, q in lines], delivery=delivery,
                        total=total + (30000 if delivery == "express" else 15000), status="placed")
        return {"ok": True, "order": r["item"]}

    @read
    def my_orders(self, **_):
        return self.read("orders")

    @write
    def cancel_order(self, order_id=None, **_):
        o = self.find("orders", order_id)
        if o is None:
            return self.noop(f"không tìm thấy order_id={order_id!r}")
        if o.get("status") != "placed":
            return self.noop("đơn đã giao hoặc đã huỷ")
        o["status"] = "cancelled"
        for it in o.get("items", []):
            p = self.find("products", it.get("product_id"))
            if p is not None and "stock" in p:
                p["stock"] += it.get("quantity", 0)
        return {"ok": True, "order": o}
