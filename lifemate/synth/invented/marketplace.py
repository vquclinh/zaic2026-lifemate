"""marketplace (invented for synthetic data): a second-hand marketplace: search, save, message sellers, sell own items.
State: {listings: [{id, title, price, category, area, seller, status, mine}], saved: [listing_id], messages: [{id, listing_id, content}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class Marketplace(App):
    name = "marketplace"

    @read
    def search(self, query=None, max_price=None, area=None, **_):
        q, a = _fold(query or ""), _fold(area or "")
        out = [x for x in self.state.get("listings", []) if not x.get("mine") and x.get("status") == "selling"
               and (not q or q in _fold(x.get("title")) or q in _fold(x.get("category")))
               and (not a or a in _fold(x.get("area"))) and (max_price is None or x.get("price", 0) <= max_price)]
        return {"ok": True, "listings": sorted((dict(x) for x in out), key=lambda x: x.get("price", 0))}

    @write
    def save_listing(self, listing_id=None, **_):
        if self.find("listings", listing_id) is None:
            return self.noop(f"không tìm thấy listing_id={listing_id!r}")
        saved = self.state.setdefault("saved", [])
        if listing_id in saved:
            return self.noop("tin đã lưu trước đó")
        saved.append(listing_id)
        return {"ok": True, "saved": saved}

    @write
    def message_seller(self, listing_id=None, content=None, **_):
        x = self.find("listings", listing_id)
        if x is None:
            return self.noop(f"không tìm thấy listing_id={listing_id!r}")
        r = self.create("messages", "msg", listing_id=listing_id, seller=x.get("seller"), content=content)
        return {"ok": True, "message": r["item"]}

    @write
    def post_listing(self, title=None, price=None, category=None, description=None, **_):
        r = self.create("listings", "lst", title=title, price=price, category=category, note=description, status="selling", mine=True)
        return {"ok": True, "listing": r["item"]}

    @read
    def my_listings(self, **_):
        return self.read("listings", where={"mine": True})

    @write
    def mark_sold(self, listing_id=None, **_):
        x = self.find("listings", listing_id)
        if x is None or not x.get("mine"):
            return self.noop(f"không có tin của bạn với listing_id={listing_id!r}")
        if x.get("status") == "sold":
            return self.noop("tin đã đánh dấu bán rồi")
        x["status"] = "sold"
        return {"ok": True, "listing": x}
