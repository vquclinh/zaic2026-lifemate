"""photo_gallery (invented for synthetic data): the phone's photos and albums.
State: {photos: [{id, taken, place, people, tags}], albums: [{id, name, photo_ids}]}."""
from __future__ import annotations

from ..utils import _fold
from .base import App, read, write


class PhotoGallery(App):
    name = "photo_gallery"

    @read
    def search_photos(self, query=None, from_date=None, to_date=None, **_):
        q = _fold(query or "")
        out = []
        for p in self.state.get("photos", []):
            day = str(p.get("taken", ""))[:10]
            if (from_date and day < from_date) or (to_date and day > to_date):
                continue
            words = [p.get("place") or ""] + list(p.get("people") or []) + list(p.get("tags") or [])
            if q and not any(q in _fold(w) for w in words):
                continue
            out.append(dict(p))
        return {"ok": True, "photos": out}

    @read
    def list_albums(self, **_):
        return self.read("albums")

    @write
    def create_album(self, name=None, photo_ids=None, **_):
        known = {p["id"] for p in self.state.get("photos", [])}
        ids = [i for i in photo_ids or [] if i in known]
        if photo_ids and not ids:
            return self.noop("không tìm thấy ảnh nào trong photo_ids")
        r = self.create("albums", "alb", name=name, photo_ids=ids)
        return {"ok": True, "album": r["item"]}

    @write
    def add_to_album(self, album_id=None, photo_ids=None, **_):
        a = self.find("albums", album_id)
        if a is None:
            return self.noop(f"không tìm thấy album_id={album_id!r}")
        known = {p["id"] for p in self.state.get("photos", [])}
        new = [i for i in photo_ids or [] if i in known and i not in a.get("photo_ids", [])]
        if not new:
            return self.noop("không có ảnh mới để thêm")
        a.setdefault("photo_ids", []).extend(new)
        return {"ok": True, "album": a}
