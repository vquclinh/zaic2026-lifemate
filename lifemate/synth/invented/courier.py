"""courier (invented for synthetic data): sending parcels (quote, create a shipment with cash on delivery, cancel).
State: {shipments: [{id, name, phone, address, weight_kg, service, cod_amount, fee, status}]}."""
from __future__ import annotations

import math

from .base import App, read, write

BASE = {"standard": 22000, "express": 35000}


def _fee(weight_kg, service):
    extra = max(0, math.ceil(weight_kg - 1)) * (5000 if service == "standard" else 8000)
    return BASE.get(service, BASE["standard"]) + extra


class Courier(App):
    name = "courier"

    @read
    def get_quote(self, weight_kg=None, service=None, **_):
        services = [service] if service else list(BASE)
        return {"ok": True, "quotes": [{"service": s, "fee": _fee(weight_kg, s)} for s in services]}

    @write
    def create_shipment(self, receiver_name=None, receiver_phone=None, address=None, weight_kg=None, service=None, cod_amount=None, **_):
        service = service or "standard"
        r = self.create("shipments", "shp", name=receiver_name, phone=receiver_phone, address=address, weight_kg=weight_kg,
                        service=service, cod_amount=cod_amount or 0, fee=_fee(weight_kg, service), status="awaiting_pickup")
        return {"ok": True, "shipment": r["item"]}

    @read
    def list_shipments(self, **_):
        return self.read("shipments")

    @write
    def cancel_shipment(self, shipment_id=None, **_):
        s = self.find("shipments", shipment_id)
        if s is None:
            return self.noop(f"không tìm thấy shipment_id={shipment_id!r}")
        if s.get("status") != "awaiting_pickup":
            return self.noop("chỉ huỷ được đơn chưa lấy hàng")
        s["status"] = "cancelled"
        return {"ok": True, "shipment": s}
