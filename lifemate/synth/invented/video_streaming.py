"""video_streaming (invented for synthetic data): a film and series streaming app on the TV or phone.
State: {titles: [{id, title, kind, genre, episodes}], progress: [{title_id, episode, minute}], watchlist: [title_id],
now_playing: {title_id, episode} | null}."""
from __future__ import annotations

from .base import App, read, write


class VideoStreaming(App):
    name = "video_streaming"

    @read
    def search(self, query=None, kind=None, **_):
        return self.read("titles", eq={"kind": kind}, contains={("title", "genre"): query or ""})

    @read
    def continue_watching(self, **_):
        titles = {t["id"]: t for t in self.state.get("titles", [])}
        return {"ok": True, "progress": [{**p, "title": titles.get(p.get("title_id"), {}).get("title")} for p in self.state.get("progress", [])]}

    @write
    def play(self, title_id=None, episode=None, **_):
        t = self.find("titles", title_id)
        if t is None:
            return self.noop(f"không tìm thấy title_id={title_id!r}")
        if t.get("kind") == "series":
            episode = episode or 1
            if episode > t.get("episodes", episode):
                return self.noop(f"phim chỉ có {t.get('episodes')} tập")
        else:
            episode = None
        self.state["now_playing"] = {"title_id": t["id"], "episode": episode, "status": "playing"}
        return {"ok": True, "now_playing": self.state["now_playing"]}

    @write
    def add_to_watchlist(self, title_id=None, **_):
        if self.find("titles", title_id) is None:
            return self.noop(f"không tìm thấy title_id={title_id!r}")
        wl = self.state.setdefault("watchlist", [])
        if title_id in wl:
            return self.noop("đã có trong danh sách xem sau")
        wl.append(title_id)
        return {"ok": True, "watchlist": wl}
