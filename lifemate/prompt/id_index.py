"""Index of every identifier observed so far, used by the guard layer and by the optional grammar ID constraint.

IDs are values under `id` or `*_id` keys. A list of objects under key K in a result of app A is the collection
"A.K", which is how the catalog names x-ref targets (`smart_home.devices`, `contacts.contacts`)."""
from __future__ import annotations

from collections import defaultdict


def _is_id_key(key: str) -> bool:
    return key == "id" or key.endswith("_id") or key.endswith("_ids")


class IdIndex:
    def __init__(self):
        self.by_collection: dict[str, list[str]] = defaultdict(list)
        self.all_ids: set[str] = set()

    def _add(self, collection: str | None, value) -> None:
        if isinstance(value, list):
            for v in value:
                self._add(collection, v)
            return
        if not isinstance(value, (str, int)) or isinstance(value, bool) or value == "":
            return
        value = str(value)
        self.all_ids.add(value)
        if collection and value not in self.by_collection[collection]:
            self.by_collection[collection].append(value)

    def _walk(self, app: str, obj, collection: str | None) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if _is_id_key(key):
                    self._add(collection if key == "id" else None, value)
                if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
                    for item in value:
                        self._walk(app, item, f"{app}.{key}")
                elif isinstance(value, dict):
                    self._walk(app, value, collection if key == "item" else f"{app}.{key}")
        elif isinstance(obj, list):
            for item in obj:
                self._walk(app, item, collection)

    def add_call(self, call: dict, result: dict | None) -> None:
        name = call.get("name", "")
        app = name.split(".", 1)[0]
        for key, value in (call.get("arguments") or {}).items():
            if _is_id_key(key):
                self._add(None, value)
        if isinstance(result, dict) and result.get("ok") is not False:
            self._walk(app, result, None)

    @classmethod
    def from_history(cls, history: list[dict]) -> "IdIndex":
        index = cls()
        for turn in history or []:
            if turn.get("role") != "assistant":
                continue
            results = turn.get("tool_results") or []
            for i, call in enumerate(turn.get("tool_calls") or []):
                index.add_call(call, results[i] if i < len(results) else None)
        return index

    def observed(self, value, collection: str | None = None) -> bool:
        if isinstance(value, list):
            return all(self.observed(v, collection) for v in value)
        return str(value) in self.all_ids

    def ids_for(self, collection: str) -> list[str]:
        return list(self.by_collection.get(collection, []))
