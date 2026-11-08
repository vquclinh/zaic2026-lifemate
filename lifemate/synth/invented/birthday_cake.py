"""birthday_cake (invented for synthetic data, round 4, held out): ordering cakes from bakeries, with the message written
on the cake, pickup or delivery.
State: {cakes: [{id, name, bakery, flavor, size_cm, price}], orders: [{id, cake_id, cake, message, time, delivery, address,
total, status}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class BirthdayCake(App):
    name = "birthday_cake"

    @read
    def search_cakes(self, query=None, size_cm=None, **_):
        q = _fold(query or "")
        out = [c for c in self.state.get("cakes", []) if (not size_cm or c.get("size_cm") == size_cm)
               and (not q or any(q in _fold(c.get(f)) for f in ("name", "bakery", "flavor")))]
        return {"ok": True, "cakes": [dict(c) for c in out]}

    @write
    def place_order(self, cake_id=None, time=None, delivery=None, message=None, address=None, **_):
        c = self.find("cakes", cake_id)
        if c is None:
            return self.noop(f"không tìm thấy cake_id={cake_id!r}")
        if delivery == "delivery" and not address:
            return self.noop("giao tận nơi thì cần địa chỉ")
        r = self.create("orders", "ck", cake_id=c["id"], cake=c.get("name"), message=message, time=time, delivery=delivery,
                        address=address, total=c.get("price", 0) + (30000 if delivery == "delivery" else 0), status="confirmed")
        return {"ok": True, "order": r["item"]}

    @read
    def my_orders(self, **_):
        return self.read("orders")

    @write
    def change_time(self, order_id=None, time=None, **_):
        o = self.find("orders", order_id)
        if o is None:
            return self.noop(f"không tìm thấy order_id={order_id!r}")
        if o.get("status") not in ("confirmed", "baking"):
            return self.noop("đơn đã xong hoặc đã huỷ, không đổi giờ được")
        o["time"] = time
        return {"ok": True, "order": o}

    @write
    def cancel_order(self, order_id=None, **_):
        o = self.find("orders", order_id)
        if o is None:
            return self.noop(f"không tìm thấy order_id={order_id!r}")
        if o.get("status") != "confirmed":
            return self.noop("bánh đang làm hoặc đã xong, không huỷ được")
        o["status"] = "cancelled"
        return {"ok": True, "order": o}
