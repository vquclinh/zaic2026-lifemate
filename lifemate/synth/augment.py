"""Augmented copies of labelled samples (synthetic data, step A), each one checked by replaying it in the base runtime.

Operations on one source sample (its record and its initial state):

- drop_unused: uninstall some apps that neither the gold calls, the history nor their x-ref targets use. The gold
  answer cannot change: an app nobody calls cannot matter.
- add_distractors: install apps taken from other samples (with their states). Only apps of another catalog group
  than the used apps, without x-ref to another app, and whose keywords the request does not mention, so the request
  still cannot need them; never on a sample without calls (there the missing app may be the reason for no call).
- negative: uninstall every app of the catalog groups used by the gold calls; the request can no longer be served
  and the gold becomes no call, as in the train samples whose app is not installed. Only when the history does not
  use those apps.
- renumber: give the IDs of the state and the history other numbers (c_03 -> c_11, rest_01_m2 -> rest_04_m2), so
  the model copies IDs from tool results instead of expecting the usual ones.
- shuffle: install the apps in another order.
- rename: the names of a World (lifemate/synth/world.py).

The gold calls are then replayed in the base split's Session on the new state. IDs created during the replay (a new
event, a new note) take the numbers the runtime gives them on the new state, later calls use them, and every result
must equal the source result once IDs are mapped, otherwise the sample is dropped and the reason counted.
"""
from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..io.dataset import Split
from ..io.zaic import load_zaic_tools
from .world import ASK, World

TOKEN = re.compile(r"(?<![A-Za-z0-9])([a-z]+)_(\d{2,})(?![0-9])")

# Words (lower case, no diacritics) that show a request may need an app; a distractor app is never added when one
# of its words is in the request or the history.
KEYWORDS = {
    "smart_home": ["den", "quat", "dieu hoa", "rem", "o cam", "may lanh"], "home_security": ["camera", "an ninh", "bao dong", "cam bien"],
    "door_lock": ["khoa", "cua", "ma khach"], "robot_vacuum": ["robot", "hut bui", "lau nha"],
    "appliances": ["may giat", "lo vi song", "noi com", "loc khong khi", "may say"], "home_energy": ["dien nang", "tieu thu", "so dien", "kwh"],
    "alarm": ["bao thuc", "danh thuc", "bao thuc"], "reminders": ["nhac", "nho"], "calendar": ["lich", "hen", "hop", "su kien"],
    "notes": ["ghi chu", "ghi lai", "note"], "tasks": ["viec", "cong viec", "todo", "han"], "contacts": ["danh ba", "so dien thoai", "lien he"],
    "phone": ["goi", "dien thoai"], "sms": ["nhan", "tin", "sms"], "chat_ott": ["nhan", "tin", "zalo", "chat", "goi nhom"],
    "email": ["email", "mail", "thu"], "video_meeting": ["hop", "phong hop", "meeting", "zoom"],
    "banking": ["ngan hang", "chuyen khoan", "so du", "tiet kiem", "tai khoan"], "ewallet": ["vi", "nap", "qr", "chuyen tien", "momo"],
    "bill_payment": ["hoa don", "tien dien", "tien nuoc", "internet", "hoc phi", "thanh toan"], "loyalty": ["diem", "voucher", "uu dai", "thanh vien"],
    "weather": ["mua", "nang", "thoi tiet", "nhiet do", "troi"], "gold_price": ["vang", "sjc"], "fuel_price": ["xang", "dau", "ron", "diesel"],
    "lottery": ["xo so", "ve so", "do ve"], "exchange_rate": ["ty gia", "do la", "usd", "euro", "ngoai te", "doi tien", "yen"],
    "news": ["tin tuc", "bao", "thoi su"], "calculator": ["tinh", "cong", "tru", "nhan", "chia", "doi", "quy doi"],
    "maps": ["duong", "chi duong", "ban do", "bao xa", "mat bao lau", "dia diem", "gan day"],
    "food_delivery": ["dat do an", "dat mon", "giao", "quan", "an", "com", "pho", "tra sua"], "ride_hailing": ["xe", "taxi", "grab", "di"],
    "flights": ["may bay", "chuyen bay", "ve", "bay"], "shopping_list": ["mua", "danh sach mua", "di cho"],
    "package_tracking": ["don hang", "buu kien", "van don", "giao hang", "kien"], "music": ["nhac", "bai hat", "playlist", "nghe"],
    "tv": ["tivi", "tv", "kenh", "truyen hinh", "ghi hinh"], "podcast_radio": ["podcast", "radio", "sach noi", "nghe"],
    "medication": ["thuoc", "uong"], "fitness": ["buoc", "tap", "chay bo", "van dong", "suc khoe"],
    "learning": ["hoc", "khoa hoc", "tu vung", "bai"], "bike_rental": ["xe dap", "thue xe", "tram"],
    "home_automation": ["tu dong", "hen gio", "quy tac"], "household_chores": ["viec nha", "phan cong", "don dep", "rua bat"],
    "library": ["sach", "thu vien", "muon"], "subscriptions": ["goi", "dang ky", "netflix", "spotify", "huy goi"],
    # public test apps
    "stocks": ["co phieu", "chung khoan", "ma", "danh muc"], "translator": ["dich", "tieng", "nghia"],
    "grocery": ["mua", "di cho", "giao", "sieu thi", "gio"], "recipes": ["nau", "cong thuc", "mon"],
    "public_transit": ["xe buyt", "metro", "tuyen", "tram", "the xe"], "parking": ["do xe", "gui xe", "bai", "dau xe"],
    "train_bus_tickets": ["ve", "tau", "xe khach"], "ecommerce": ["mua", "dat", "san", "don", "gio"],
    "event_tickets": ["ve", "show", "su kien", "concert", "kich"], "habit_tracker": ["thoi quen", "danh dau", "chuoi"],
    "pantry": ["bep", "con", "tu"],
    # invented apps (lifemate/synth/invented)
    "hotel_booking": ["khach san", "phong", "dat phong", "nghi"], "clinic_booking": ["kham", "bac si", "nha si", "phong kham", "benh vien"],
    "table_booking": ["dat ban", "nha hang", "ban", "quan"], "car_rental": ["thue xe", "tu lai", "xe"],
    "pet_care": ["cho", "meo", "thu cung", "tam", "be"], "laundry": ["giat", "ui", "giat ui", "do"],
    "traffic_fines": ["phat nguoi", "phat", "bien so", "nop phat"], "air_quality": ["khong khi", "aqi", "bui min", "o nhiem", "khau trang"],
    "sports": ["tran", "da", "doi", "bong da", "lich thi dau"], "home_delivery": ["gas", "binh", "nuoc", "giao"],
    "school_portal": ["diem", "hoc", "co giao", "chu nhiem", "thoi khoa bieu"], "gym_classes": ["lop", "tap", "yoga", "gym", "zumba"],
    "mobile_carrier": ["goi cuoc", "data", "4g", "5g", "tai khoan chinh", "nha mang", "goi"],
    "expense_tracker": ["chi tieu", "thu chi", "ngan sach", "ghi so", "khoan chi", "tieu"],
    "toll_account": ["etc", "vetc", "epass", "thu phi", "tram", "khong dung"],
    "public_services": ["can cuoc", "cccd", "tam tru", "ho chieu", "thu tuc", "ho so", "dich vu cong"],
    "lunar_calendar": ["am", "lich am", "ram", "mung", "can chi"],
    "phone_settings": ["wifi", "bluetooth", "am luong", "do sang", "may bay", "im lang", "tiet kiem pin", "rung"],
    "timer": ["hen gio", "bam gio", "dem nguoc", "phut"], "cinema": ["phim", "rap", "ve", "suat chieu"],
    "home_repair": ["tho", "sua", "hu", "dien", "nuoc", "may lanh", "dieu hoa"],
    "house_cleaning": ["giup viec", "don nha", "don dep", "ve sinh", "nau an"],
    "connected_car": ["xe dien", "pin xe", "tram sac", "sac", "dieu hoa xe", "khoa xe"],
    "baby_tracker": ["be", "bu", "sua", "ta", "ngu", "an dam"], "insurance": ["bao hiem", "boi thuong", "hop dong"],
    "pharmacy": ["thuoc", "nha thuoc", "hop", "vi"], "photo_gallery": ["anh", "album", "hinh"],
    "salon_spa": ["cat toc", "goi dau", "nail", "spa", "lam mong", "uon", "nhuom"],
    "power_outage": ["cup dien", "cat dien", "mat dien", "dien"], "marketplace": ["do cu", "dang ban", "ban", "nguoi ban", "mua lai"],
    "health_metrics": ["huyet ap", "duong huyet", "can nang", "nhip tim", "nhiet do", "do"],
    "family_locator": ["o dau", "vi tri", "toi noi", "ve toi", "dinh vi"], "courier": ["gui hang", "ship", "thu ho", "don", "buu pham"],
    "court_booking": ["san", "cau long", "bong da", "tennis", "pickleball"],
    "vehicle_care": ["thay nhot", "bao duong", "garage", "lop", "ac quy", "rua xe"],
    "video_streaming": ["phim", "tap", "xem tiep", "phim bo"], "parental_control": ["ipad", "may tinh bang", "con", "chan", "gioi han", "ngat mang"],
}


# Apps whose code reads another app's state without an x-ref parameter (bill_payment pays from the e-wallet).
IMPLICIT_REFS = {"bill_payment": {"ewallet"}}


def fold(text) -> str:
    import unicodedata
    t = unicodedata.normalize("NFD", str(text or "").lower()).replace("đ", "d")
    return " ".join("".join(c for c in t if not unicodedata.combining(c)).split())


def _app(name: str) -> str:
    return name.split(".", 1)[0] if isinstance(name, str) else ""


def _calls(sample: dict):
    for turn in sample.get("history") or []:
        if turn.get("role") == "assistant":
            yield from turn.get("tool_calls") or []
    yield from sample["label"]["tool_calls"]


def used_apps(sample: dict) -> set[str]:
    """Apps that the history or the gold calls use (sys.ask_missing_info counts for the app it asks about)."""
    out = set()
    for call in _calls(sample):
        name = call.get("name", "")
        if name == ASK:
            out.add(_app((call.get("arguments") or {}).get("tool_name", "")))
        else:
            out.add(_app(name))
    return out - {"", "sys"}


def history_apps(sample: dict) -> set[str]:
    out = set()
    for turn in sample.get("history") or []:
        for call in turn.get("tool_calls") or [] if turn.get("role") == "assistant" else []:
            out.add(_app(call.get("name", "")) if call.get("name") != ASK
                    else _app((call.get("arguments") or {}).get("tool_name", "")))
    return out - {"", "sys"}


def spoken_text(sample: dict) -> str:
    parts = [sample.get("audio_text") or ""]
    parts += [t.get("audio_text") or t.get("text") or "" for t in sample.get("history") or []]
    return fold(" ".join(parts))


def _mentions(text: str, app: str) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text) for k in KEYWORDS.get(app, [app.replace("_", " ")]))


@dataclass
class Base:
    """The labelled split that synthetic samples are made from, with its initial states (training data only)."""

    split: Split
    catalog: dict
    module: object
    states: dict
    app_tools: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    refs: dict = field(default_factory=dict)  # app -> apps its parameters x-ref (other than itself)

    @classmethod
    def load(cls, split_dir: str | Path, ids=None) -> "Base":
        split = Split.load(split_dir)
        catalog = json.loads(split.catalog_path.read_text(encoding="utf-8"))
        module = load_zaic_tools(split.split_dir, split.name).module
        wanted = set(ids) if ids is not None else None
        env = split.split_dir / f"{split.name}_environment"
        states = {s["id"]: json.loads((env / s["id"] / "state.json").read_text(encoding="utf-8"))
                  for s in split.samples if wanted is None or s["id"] in wanted}
        base = cls(split, catalog, module, states)
        for app in catalog["apps"]:
            base.app_tools[app["id"]] = [t["name"] for t in app.get("tools", [])]
            base.groups[app["id"]] = app.get("group", app["id"])
            refs = {_app(p["x-ref"]) for t in app.get("tools", [])
                    for p in ((t.get("parameters") or {}).get("properties") or {}).values() if p.get("x-ref")}
            base.refs[app["id"]] = (refs | IMPLICIT_REFS.get(app["id"], set())) - {app["id"]}
        return base

    def samples(self, ids=None) -> list[dict]:
        wanted = set(ids) if ids is not None else None
        return [s for s in self.split.samples if s["id"] in self.states and (wanted is None or s["id"] in wanted)]

    def needed(self, apps: set[str]) -> set[str]:
        out, todo = set(), list(apps)
        while todo:
            a = todo.pop()
            if a not in out:
                out.add(a)
                todo += list(self.refs.get(a, ()))
        return out

    def session(self, sample_id: str, state: dict):
        return self.module.executor.Session(sample_id, copy.deepcopy(state), self.catalog)


# -- app operations (base names) ---------------------------------------------------------------------
def _uninstall(sample: dict, state: dict, app: str) -> None:
    sample["context"]["installed_apps"].pop(app, None)
    state.pop(app, None)
    state["_meta"]["tools"] = [t for t in state["_meta"].get("tools", []) if _app(t) != app]


def _install(sample: dict, state: dict, app: str, tools: list[str], app_state) -> None:
    sample["context"]["installed_apps"][app] = {"tools": list(tools)}
    state[app] = copy.deepcopy(app_state)
    state["_meta"]["tools"] = sorted(set(state["_meta"].get("tools", [])) | set(tools))


def drop_unused(base: Base, sample: dict, state: dict, rng: random.Random, p: float = 0.35, keep=()) -> list[str]:
    needed = base.needed(used_apps(sample)) | set(keep)
    installed = list(sample["context"]["installed_apps"])
    optional = [a for a in installed if a not in needed]
    rng.shuffle(optional)
    room = max(0, len(installed) - max(3, len(needed & set(installed))))
    dropped = [a for a in optional if rng.random() < p][:room]
    for a in dropped:
        _uninstall(sample, state, a)
    return dropped


def remove_apps(sample: dict, state: dict, apps) -> None:
    """Uninstall `apps` unconditionally (held-out apps of the unseen-app dev set)."""
    for a in list(apps):
        if a in sample["context"]["installed_apps"] or a in state:
            _uninstall(sample, state, a)


def add_distractors(base: Base, sample: dict, state: dict, rng: random.Random, pool: dict, k: int,
                    banned=()) -> list[str]:
    if not sample["label"]["tool_calls"]:
        return []
    used = used_apps(sample)
    used_groups = {base.groups.get(a) for a in used}
    text = spoken_text(sample)
    installed = set(sample["context"]["installed_apps"])
    options = [a for a in pool if a not in installed and a not in banned and not base.refs.get(a)
               and base.groups.get(a) not in used_groups and not _mentions(text, a)]
    rng.shuffle(options)
    added = []
    for a in options[:k]:
        _install(sample, state, a, base.app_tools[a], rng.choice(pool[a]))
        added.append(a)
    return added


def make_negative(base: Base, sample: dict, state: dict) -> bool:
    """Uninstall every app of the groups that the gold calls use; the gold becomes no call."""
    gold_apps = {(_app((c.get("arguments") or {}).get("tool_name", "")) if c["name"] == ASK else _app(c["name"]))
                 for c in sample["label"]["tool_calls"]} - {"", "sys"}
    if not gold_apps:
        return False
    groups = {base.groups.get(a) for a in gold_apps}
    removed = {a for a in sample["context"]["installed_apps"] if base.groups.get(a) in groups} | gold_apps
    if removed & history_apps(sample):
        return False
    if len(set(sample["context"]["installed_apps"]) - removed) < 2:
        return False
    for a in removed:
        _uninstall(sample, state, a)
    sample["label"] = {"tool_calls": [], "tool_results": [], "final_state": {}}
    return True


def shuffle_apps(sample: dict, rng: random.Random) -> None:
    items = list(sample["context"]["installed_apps"].items())
    rng.shuffle(items)
    sample["context"]["installed_apps"] = dict(items)


# -- IDs ---------------------------------------------------------------------------------------------
def map_ids(obj, mapping: dict):
    """`obj` with every ID token replaced through `mapping` (strings, dict keys, nested)."""
    if not mapping:
        return copy.deepcopy(obj)
    if isinstance(obj, str):
        return TOKEN.sub(lambda m: mapping.get(m.group(0), m.group(0)), obj)
    if isinstance(obj, list):
        return [map_ids(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {map_ids(k, mapping) if isinstance(k, str) else k: map_ids(v, mapping) for k, v in obj.items()}
    return obj


def _tokens(obj, out: set) -> set:
    if isinstance(obj, str):
        out.update(m.group(0) for m in TOKEN.finditer(obj))
    elif isinstance(obj, list):
        for x in obj:
            _tokens(x, out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _tokens(k, out)
            _tokens(v, out)
    return out


def renumber_map(sample: dict, state: dict, rng: random.Random) -> dict:
    """New numbers for the ID tokens of the state and the history: per prefix, increasing with random gaps (two
    digits), or random numbers of the same width (longer codes)."""
    tokens = _tokens({k: v for k, v in state.items() if k != "_meta"}, set())
    _tokens(sample.get("history") or [], tokens)
    tokens.discard(sample["id"])
    by_prefix: dict[tuple[str, int], list[int]] = {}
    for t in tokens:
        m = TOKEN.fullmatch(t)
        by_prefix.setdefault((m.group(1), len(m.group(2))), []).append(int(m.group(2)))
    mapping = {}
    for (prefix, width), numbers in by_prefix.items():
        numbers = sorted(set(numbers))
        top = 10 ** width - 1
        if width == 2:
            span = min(top, max(numbers) + len(numbers) + rng.randint(3, 25))
            if span < len(numbers):
                continue
            new = sorted(rng.sample(range(1, span + 1), len(numbers)))
        else:
            new = rng.sample(range(10 ** (width - 1), top + 1), len(numbers))
        for old, n in zip(numbers, new):
            mapping[f"{prefix}_{old:0{width}d}"] = f"{prefix}_{n:0{width}d}"
    return mapping


def _align(orig, new, mapping: dict, values: set) -> None:
    """Learn the numbers of IDs created by the replay: where the source result has an unknown ID token, the replayed
    result has the new one at the same place."""
    if isinstance(orig, dict) and isinstance(new, dict):
        for k in orig:
            if k in new:
                _align(orig[k], new[k], mapping, values)
    elif isinstance(orig, list) and isinstance(new, list) and len(orig) == len(new):
        for a, b in zip(orig, new):
            _align(a, b, mapping, values)
    elif isinstance(orig, str) and isinstance(new, str):
        a, b = TOKEN.findall(orig), TOKEN.findall(new)
        if len(a) == len(b):
            for (pa, na), (pb, nb) in zip(a, b):
                ta, tb = f"{pa}_{na}", f"{pb}_{nb}"
                if ta not in mapping and pa == pb:
                    mapping[ta] = tb
                    values.add(tb)


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


# Result fields computed from IDs by the runtime (door_lock: the guest code hashes the lock ID); they may change.
DERIVED_KEYS = {"code"}


def _diff(a, b, key=None):
    """Leaves where `a` and `b` differ, as (key, a value, b value)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            yield from _diff(a.get(k), b.get(k), k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            yield from _diff(x, y, key)
    elif not _same(a, b):
        yield key, a, b


def replay(base: Base, sample: dict, state: dict, mapping: dict, source_results: list):
    """Run the gold calls on `state` (IDs mapped). Returns (calls, results, final_state, reason, prefixes); reason
    is None when every result equals the mapped source result (up to DERIVED_KEYS), prefixes are the ID prefixes
    found where they differ."""
    session = base.session(sample["id"], state)
    before = copy.deepcopy(session.states)
    mapping = dict(mapping)
    values = set(mapping.values())
    calls, results = [], []
    for i, call in enumerate(sample["label"]["tool_calls"]):
        args = map_ids(call.get("arguments") or {}, mapping)
        result = session.call(call["name"], args)
        if i < len(source_results):
            _align(source_results[i], result, mapping, values)
        calls.append({"name": call["name"], "arguments": map_ids(call.get("arguments") or {}, mapping)})
        results.append(result)
    reason, prefixes = None, set()
    for i, call in enumerate(calls):
        diffs = [d for d in _diff(map_ids(source_results[i], mapping), results[i]) if d[0] not in DERIVED_KEYS] \
            if i < len(source_results) else []
        if not _same(call["arguments"], session.calls[i]["arguments"]):
            reason = "created id used before it was seen"
        elif diffs:
            reason = "result differs"
            for _, x, y in diffs:
                prefixes |= {m.group(1) for v in (x, y) if isinstance(v, str) for m in TOKEN.finditer(v)}
        elif results[i].get("ok") is False:
            reason = "gold call rejected"
        if reason:
            break
    changed = {app: st for app, st in session.states.items() if st != before.get(app)}
    return calls, results, changed, reason, prefixes


# -- the whole recipe -----------------------------------------------------------------------------------
@dataclass
class Recipe:
    renumber: float = 0.7
    drop: float = 0.5  # chance to drop some unused apps
    drop_each: float = 0.35
    distract: float = 0.35
    max_distractors: int = 3
    shuffle: float = 0.5
    negative: bool = False


def augment(base: Base, source: dict, world: World, rng: random.Random, recipe: Recipe, pool: dict,
            new_id: str, holdout=()) -> tuple[dict | None, dict | None, dict]:
    """(sample, state, info) of one synthetic copy of `source` in `world`; sample is None when it was dropped
    (info["dropped"] says why)."""
    sample = copy.deepcopy(source)
    state = copy.deepcopy(base.states[source["id"]])
    info: dict = {"source_id": source["id"], "world": world.index, "ops": []}
    remove_apps(sample, state, set(holdout) - used_apps(sample))
    if recipe.negative:
        if not make_negative(base, sample, state):
            info["dropped"] = "no negative"
            return None, None, info
        info["ops"].append("negative")
    elif rng.random() < recipe.drop:
        if drop_unused(base, sample, state, rng, recipe.drop_each):
            info["ops"].append("drop")
    if not recipe.negative and rng.random() < recipe.distract:
        if add_distractors(base, sample, state, rng, pool, rng.randint(1, recipe.max_distractors), holdout):
            info["ops"].append("distract")
    mapping = renumber_map(sample, state, rng) if rng.random() < recipe.renumber else {}
    if mapping:
        info["ops"].append("renumber")
    if rng.random() < recipe.shuffle:
        shuffle_apps(sample, rng)
        info["ops"].append("shuffle")
    source_results = (source["label"].get("tool_results") or []) if not recipe.negative else []
    raw = state
    for _ in range(4):
        state = map_ids({k: v for k, v in raw.items() if k != "_meta"}, mapping) | {"_meta": raw["_meta"]}
        calls, results, changed, reason, prefixes = replay(base, sample, state, mapping, source_results)
        if not (reason == "result differs" and mapping and prefixes):
            break
        # an ID prefix shared by two collections (ewallet and banking transactions): keep its numbers
        mapping = {k: v for k, v in mapping.items() if TOKEN.fullmatch(k).group(1) not in prefixes}
    if not mapping and "renumber" in info["ops"]:
        info["ops"].remove("renumber")
    if reason:
        info["dropped"] = reason
        return None, None, info
    history = map_ids(sample.get("history") or [], mapping)
    for turn in history:
        if turn.get("role") == "assistant" and turn.get("tool_calls"):
            turn["tool_calls"] = [world.call(c) for c in turn["tool_calls"]]
    sample["history"] = history
    sample["context"]["installed_apps"] = {
        world.app_map.get(a, a): {"tools": [world.tool(t) for t in v.get("tools", [])]}
        for a, v in sample["context"]["installed_apps"].items()}
    sample["label"] = {"tool_calls": [world.call(c) for c in calls], "tool_results": results,
                       "final_state": {world.app_map.get(a, a): st for a, st in changed.items()}}
    sample["id"] = new_id
    sample["source_id"] = source.get("source_id", source["id"]) if source.get("carrier_id") else source["id"]
    state["_meta"] = dict(state["_meta"], question_id=new_id,
                          aliases=world.aliases(sorted(state["_meta"].get("tools", []))))
    if world.index:
        info["ops"].append("rename")
    sample["synth"] = {"world": world.index, "ops": info["ops"]}
    return sample, state, info


def distractor_pool(base: Base, ids, holdout=()) -> dict:
    """{app: [states]} from the initial states of `ids`."""
    pool: dict = {}
    for sid in ids:
        st = base.states.get(sid)
        if not st:
            continue
        for app, app_state in st.items():
            if app != "_meta" and app not in holdout and app in base.app_tools:
                pool.setdefault(app, []).append(app_state)
    return pool
