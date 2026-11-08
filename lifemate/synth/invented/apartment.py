"""apartment (invented for synthetic data, round 4, held out): the residents' app of an apartment building (monthly fees,
guest registration, shared amenities, repair requests).
State: {fees: [{id, month, kind, amount, due, status}], guests: [{id, name, date, plate}],
amenities: [{id, name, open, close}], bookings: [{id, amenity_id, amenity, start, hours, status}],
tickets: [{id, category, description, status}]}."""
from __future__ import annotations

from datetime import datetime, timedelta

from .base import App, read, write


class Apartment(App):
    name = "apartment"

    @read
    def list_fees(self, status=None, **_):
        return self.read("fees", eq={"status": status})

    @write
    def pay_fee(self, fee_id=None, **_):
        f = self.find("fees", fee_id)
        if f is None:
            return self.noop(f"không tìm thấy fee_id={fee_id!r}")
        if f.get("status") == "paid":
            return self.noop("khoản phí này đã đóng")
        f["status"] = "paid"
        return {"ok": True, "fee": f}

    @write
    def register_guest(self, name=None, date=None, plate=None, **_):
        r = self.create("guests", "gst", name=name, date=date, plate=plate)
        return {"ok": True, "guest": r["item"]}

    @read
    def list_amenities(self, **_):
        out = []
        for a in self.state.get("amenities", []):
            booked = [{"start": b.get("start"), "hours": b.get("hours")} for b in self.state.get("bookings", [])
                      if b.get("amenity_id") == a.get("id") and b.get("status") == "booked"]
            out.append(dict(a, booked=booked))
        return {"ok": True, "amenities": out}

    @write
    def book_amenity(self, amenity_id=None, start=None, hours=None, **_):
        a = self.find("amenities", amenity_id)
        if a is None:
            return self.noop(f"không tìm thấy amenity_id={amenity_id!r}")
        t0 = datetime.fromisoformat(str(start))
        t1 = t0 + timedelta(hours=hours or 1)
        if t0.strftime("%H:%M") < a.get("open", "00:00") or t1.strftime("%H:%M") > a.get("close", "23:59") or t1.date() != t0.date():
            return self.noop(f"{a.get('name')} mở từ {a.get('open')} đến {a.get('close')}")
        for b in self.state.get("bookings", []):
            if b.get("amenity_id") == amenity_id and b.get("status") == "booked":
                b0 = datetime.fromisoformat(str(b.get("start")))
                if b0 < t1 and t0 < b0 + timedelta(hours=b.get("hours", 1)):
                    return self.noop("khung giờ này đã có người đặt")
        r = self.create("bookings", "amb", amenity_id=a["id"], amenity=a.get("name"), start=start, hours=hours or 1, status="booked")
        return {"ok": True, "booking": r["item"]}

    @write
    def report_issue(self, category=None, description=None, **_):
        r = self.create("tickets", "tk", category=category, description=description, status="open")
        return {"ok": True, "ticket": r["item"]}
