"""home_repair (invented for synthetic data): booking a repair technician at home.
State: {services: [{id, name, category, base_fee}], requests: [{id, service_id, time, note, status}]}."""
from __future__ import annotations

from .base import App, read, write


class HomeRepair(App):
    name = "home_repair"

    @read
    def list_services(self, category=None, **_):
        return self.read("services", eq={"category": category})

    @write
    def book_repair(self, service_id=None, time=None, note=None, **_):
        s = self.find("services", service_id)
        if s is None:
            return self.noop(f"không tìm thấy service_id={service_id!r}")
        r = self.create("requests", "rep", service_id=s["id"], time=time, note=note, status="scheduled")
        return {"ok": True, "request": r["item"]}

    @read
    def my_requests(self, **_):
        return self.read("requests")

    @write
    def cancel_request(self, request_id=None, **_):
        r = self.find("requests", request_id)
        if r is None:
            return self.noop(f"không tìm thấy request_id={request_id!r}")
        if r.get("status") == "cancelled":
            return self.noop("yêu cầu đã huỷ trước đó")
        r["status"] = "cancelled"
        return {"ok": True, "request": r}
