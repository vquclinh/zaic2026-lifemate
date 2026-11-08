"""Renamed worlds (synthetic data, tier 2): the same apps under other app, tool and parameter names.

The private test may hold apps the model has never seen, so it has to read each tool's schema instead of recalling
names it was trained on. A world renames every app, tool and parameter of a catalog (synonyms, word order, snake or
camel case), keeps types, enums, descriptions and x- annotations, and updates the names quoted in descriptions,
`required`, `x-one-of` and `x-ref`. Values are never renamed: enums, IDs and states stay those of the base split,
so the base runtime still executes every call after translation (synth/shim).

World 0 is the identity, used for augmentations that keep the names (ID renumbering, distractor apps, negatives).
"""
from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass, field

ASK = "sys.ask_missing_info"

VERBS = {
    "list": ["get", "fetch", "show", "browse", "view"], "get": ["fetch", "read", "view", "lookup", "query"],
    "search": ["find", "lookup", "query", "look_up"], "find": ["search", "lookup", "locate"],
    "create": ["add", "new", "make"], "add": ["create", "insert", "put"], "update": ["edit", "modify", "change"],
    "delete": ["remove", "erase", "drop"], "remove": ["delete", "drop", "erase"], "cancel": ["void", "abort", "revoke"],
    "send": ["post", "deliver", "push"], "set": ["change", "adjust", "configure"], "pay": ["settle", "make_payment"],
    "book": ["reserve", "order"], "reserve": ["book", "hold"], "play": ["start", "stream"], "read": ["get", "view"],
    "check": ["verify", "inspect"], "schedule": ["plan", "arrange"], "place": ["submit", "make"],
    "start": ["begin", "launch"], "stop": ["end", "halt"], "complete": ["finish", "done", "close"],
    "log": ["record", "track"], "save": ["store", "keep"], "control": ["operate", "manage"], "run": ["execute", "trigger"],
    "open": ["create", "start"], "transfer": ["send_money", "move_money"], "convert": ["exchange", "translate"],
    "track": ["trace", "follow"], "redeem": ["claim", "use"], "subscribe": ["follow", "sign_up"],
    "enroll": ["register", "join"], "join": ["enter", "attend"], "assign": ["give", "allocate"],
    "acknowledge": ["ack", "confirm"], "arm": ["activate", "enable"], "grant": ["give", "issue"],
    "reschedule": ["move", "postpone"], "archive": ["store", "file"], "reply": ["respond", "answer"],
    "calculate": ["compute", "evaluate"], "append": ["add_to", "extend"], "record": ["capture", "save"],
    "tune": ["switch_to", "change_channel"],
}
NOUNS = {
    "event": ["appointment", "entry"], "events": ["appointments", "entries"], "message": ["msg", "text"],
    "status": ["state", "info"], "balance": ["funds", "account_balance"], "price": ["rate", "cost"],
    "alert": ["warning", "notification"], "alerts": ["warnings", "notifications"], "order": ["purchase"],
    "recent": ["latest", "last"], "chats": ["conversations", "threads"], "chat": ["conversation", "thread"],
    "bills": ["invoices"], "transactions": ["history", "statements"], "beneficiaries": ["payees", "recipients"],
    "forecast": ["outlook", "prediction"], "current": ["now", "today"], "headlines": ["top_news", "news"],
    "restaurants": ["places", "eateries"], "menu": ["dishes"], "tracks": ["songs"], "playlist": ["mix"],
    "guide": ["schedule", "programs"], "courses": ["classes"], "lesson": ["class"], "bikes": ["bicycles"],
    "rules": ["automations"], "rule": ["automation"], "chores": ["housework"], "savings": ["deposit"],
    "vouchers": ["coupons"], "points": ["rewards"], "route": ["directions", "path"], "workout": ["exercise"],
    "goal": ["target"], "light": ["lamp"], "camera": ["cam"], "locks": ["doors"], "lock": ["door"],
    "meetings": ["calls", "sessions"], "ride": ["trip"], "bookings": ["reservations"], "delivery": ["shipment"],
    "quotes": ["estimates", "fares"], "usage": ["consumption"], "draft": ["compose"], "ticket": ["slip"],
}
PARAMS = {
    "query": ["keyword", "q", "search_text", "term", "text"], "content": ["message", "text", "body_text"],
    "body": ["content", "text", "message_body"], "amount": ["value", "money", "sum_vnd"],
    "start": ["start_time", "begin", "from_time"], "end": ["end_time", "finish", "until"],
    "date": ["day", "on_date", "date_value"], "time": ["at", "at_time", "clock_time"], "title": ["heading", "subject_line"],
    "note": ["memo", "remark", "comment"], "limit": ["max_results", "count", "top_n", "max_items"],
    "type": ["kind", "category"], "mode": ["setting", "option"], "label": ["tag", "caption"],
    "location": ["place", "venue", "where"], "action": ["operation", "command"], "power": ["on_off", "state"],
    "phone": ["phone_no", "mobile"], "phone_number": ["phone_no", "msisdn", "mobile_number"],
    "attendees": ["participants", "guests"], "repeat": ["recurrence", "frequency"], "enabled": ["active", "is_on"],
    "subject": ["topic", "title"], "to": ["recipient", "send_to"], "cc": ["copy_to"], "near": ["around", "close_to"],
    "origin": ["from_place", "start_point"], "destination": ["to_place", "end_point"], "address": ["addr", "delivery_address"],
    "payment": ["pay_method", "payment_method"], "pickup": ["pickup_point", "from_address"],
    "dropoff": ["dropoff_point", "to_address"], "vehicle": ["car_type", "vehicle_type"], "passengers": ["pax", "people"],
    "volume": ["sound_level", "level"], "channel": ["station", "tv_channel"], "minutes": ["duration", "mins"],
    "brightness": ["dim_level", "light_level"], "temperature": ["temp", "target_temp"], "speed": ["level", "fan_speed"],
    "color": ["colour", "light_color"], "room": ["area", "zone"], "quantity": ["qty", "count"], "items": ["products", "lines"],
    "due": ["deadline", "due_date"], "priority": ["importance", "level"], "status": ["state"],
    "province": ["region", "city"], "topic": ["category", "subject"], "period": ["range", "window"],
    "days": ["num_days"], "steps": ["step_count"], "value": ["number", "input_value"], "expression": ["formula", "math"],
    "from_currency": ["source_currency", "base"], "to_currency": ["target_currency", "quote"],
    "seat_class": ["cabin", "fare_class"], "since": ["from_date", "after"], "date_from": ["from_date", "start_date"],
    "date_to": ["to_date", "end_date"], "name": ["full_name", "title"], "email": ["email_address", "mail"],
}
ID_NOUNS = {"contact": ["person", "recipient", "friend"], "event": ["appointment", "entry"], "device": ["thing", "appliance"],
            "chat": ["conversation", "thread"], "email": ["mail", "message"], "alarm": ["wake", "timer"],
            "reminder": ["memo", "notice"], "account": ["acct", "wallet"], "beneficiary": ["payee", "recipient"],
            "bill": ["invoice"], "order": ["purchase"], "restaurant": ["place", "eatery"], "track": ["song"],
            "playlist": ["mix"], "ride": ["trip"], "booking": ["reservation"], "task": ["todo", "job"],
            "note": ["memo"], "meeting": ["call", "session"], "course": ["class"], "episode": ["show"]}
APPS = {
    "calendar": ["agenda", "schedule", "lich", "planner"], "contacts": ["phonebook", "danh_ba", "address_book", "people"],
    "sms": ["messages", "text_sms", "tin_nhan"], "chat_ott": ["messenger", "chat", "zalo_chat", "ott"],
    "email": ["mail", "gmail_box", "inbox"], "banking": ["bank", "ngan_hang", "mobile_banking"],
    "ewallet": ["wallet", "vi_dien_tu", "epay"], "smart_home": ["home", "nha_thong_minh", "home_iot"],
    "alarm": ["clock", "bao_thuc", "wakeup"], "reminders": ["reminder", "nhac_viec", "memos"],
    "weather": ["forecast", "thoi_tiet", "weather_app"], "notes": ["notebook", "ghi_chu", "memo"],
    "tasks": ["todo", "todos", "viec_can_lam"], "bill_payment": ["bills", "hoa_don", "utility_pay"],
    "food_delivery": ["food", "giao_do_an", "eats"], "ride_hailing": ["taxi", "rides", "dat_xe"],
    "maps": ["map", "ban_do", "navigation"], "music": ["songs", "nhac", "player"], "tv": ["television", "smart_tv"],
    "phone": ["dialer", "calls", "dien_thoai"], "flights": ["airline", "ve_may_bay", "air_tickets"],
}


def _camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


@dataclass
class World:
    index: int
    catalog: dict
    app_map: dict = field(default_factory=dict)  # base app -> app
    tool_map: dict = field(default_factory=dict)  # base tool -> tool
    param_maps: dict = field(default_factory=dict)  # base tool -> {base param: param}

    def aliases(self, base_tools) -> dict:
        """{tool: [base tool, {param: base param}]} for the given base tools (the per-sample table of the shim)."""
        out = {}
        for t in base_tools:
            if t == ASK or t not in self.tool_map:
                continue
            out[self.tool_map[t]] = [t, {v: k for k, v in self.param_maps.get(t, {}).items()}]
        return out

    def tool(self, name: str) -> str:
        return self.tool_map.get(name, name)

    def call(self, call: dict) -> dict:
        """A base call in this world's names (sys.ask_missing_info: its tool_name and params as well)."""
        name = call.get("name", "")
        args = dict(call.get("arguments") or {})
        if name == ASK:
            tool = args.get("tool_name")
            if isinstance(tool, str) and tool in self.tool_map:
                pmap = self.param_maps.get(tool, {})
                args["tool_name"] = self.tool_map[tool]
                if isinstance(args.get("params"), list):
                    args["params"] = [pmap.get(p, p) for p in args["params"]]
            return {"name": name, "arguments": args}
        pmap = self.param_maps.get(name, {})
        return {"name": self.tool(name), "arguments": {pmap.get(k, k): v for k, v in args.items()}}


def _variant(tokens: list[str], table: dict, rng: random.Random, p: float) -> list[str]:
    out = []
    for t in tokens:
        options = table.get(t)
        out.append(rng.choice(options) if options and rng.random() < p else t)
    return out


def _rename_tool(short: str, rng: random.Random, p: float) -> str:
    tokens = short.split("_")
    tokens = _variant(tokens[:1], VERBS, rng, p) + _variant(tokens[1:], NOUNS, rng, p) if tokens else tokens
    if len(tokens) == 2 and rng.random() < 0.15:  # list_events -> events_list
        tokens = tokens[::-1]
    return "_".join(tokens)


def _rename_param(name: str, rng: random.Random, p: float) -> str:
    if name in PARAMS and rng.random() < p:
        return rng.choice(PARAMS[name])
    if name.endswith("_id"):
        stem = name[:-3]
        if stem in ID_NOUNS and rng.random() < p:
            return rng.choice(ID_NOUNS[stem]) + "_id"
    return name


def make_world(base_catalog: dict, index: int, p: float = 0.6, keep_apps: set | None = None) -> World:
    """World `index` of `base_catalog` (0: identity). `p` is the chance that a name with known synonyms changes;
    every world also picks snake or camel case for tool and parameter names. Apps in `keep_apps` keep their names."""
    if index == 0:
        tools = [t["name"] for a in base_catalog["apps"] for t in a.get("tools", [])]
        return World(0, copy.deepcopy(base_catalog), {a["id"]: a["id"] for a in base_catalog["apps"]},
                     {t: t for t in tools}, {})
    rng = random.Random(1000 + index)
    camel = rng.random() < 0.4
    style = _camel if camel else (lambda s: s)
    keep = set(keep_apps or ()) | {"sys"}
    world = World(index, {})
    used_apps = set()
    for app in base_catalog["apps"]:
        aid = app["id"]
        new = aid
        if aid not in keep:
            options = APPS.get(aid)
            if options and rng.random() < p:
                new = rng.choice(options)
            elif rng.random() < 0.3:
                new = rng.choice(["my_", "", "vn_"]) + aid + rng.choice(["", "_app", "_pro"])
            new = style(new) if "_" in new and camel else new
        if new in used_apps or (new != aid and any(a["id"] == new for a in base_catalog["apps"])):
            new = aid
        used_apps.add(new)
        world.app_map[aid] = new
    for app in base_catalog["apps"]:
        aid = app["id"]
        used_tools = set()
        app_params: dict = {}
        for tool in app.get("tools", []):
            base_name = tool["name"]
            if aid in keep:
                world.tool_map[base_name] = base_name
                continue
            short = base_name.split(".", 1)[1]
            new_short = style(_rename_tool(short, rng, p))
            if new_short in used_tools:
                new_short = style(short)
            used_tools.add(new_short)
            world.tool_map[base_name] = f"{world.app_map[aid]}.{new_short}"
            pmap, used = {}, set()
            for param in (tool.get("parameters") or {}).get("properties") or {}:
                if param not in app_params:  # one name per parameter within an app, as real apps are written
                    app_params[param] = style(_rename_param(param, rng, p))
                new_param = app_params[param]
                for fallback in (style(param), param, f"{param}_2", f"{param}_3"):
                    if new_param not in used:
                        break
                    new_param = fallback
                used.add(new_param)
                pmap[param] = new_param
            world.param_maps[base_name] = pmap
    world.catalog = rename_catalog(base_catalog, world)
    return world


def _replace_names(text: str, world: World, tool_params: dict | None = None) -> str:
    if not isinstance(text, str):
        return text
    for old, new in sorted(world.tool_map.items(), key=lambda kv: -len(kv[0])):
        if old != new:
            text = re.sub(rf"(?<![\w.]){re.escape(old)}(?![\w])", new, text)
    for old, new in (tool_params or {}).items():
        if old != new:
            text = re.sub(rf"(?<![\w.]){re.escape(old)}(?![\w])", new, text)
    return text


def rename_catalog(base_catalog: dict, world: World) -> dict:
    out = copy.deepcopy(base_catalog)
    for app in out["apps"]:
        aid = app["id"]
        app["id"] = world.app_map.get(aid, aid)
        for tool in app.get("tools", []):
            base_name = tool["name"]
            pmap = world.param_maps.get(base_name, {})
            tool["name"] = world.tool(base_name)
            tool["app"] = app["id"]
            tool["description"] = _replace_names(tool.get("description", ""), world, pmap)
            params = tool.get("parameters") or {}
            props = params.get("properties") or {}
            new_props = {}
            for k, spec in props.items():
                spec = dict(spec)
                if "description" in spec:
                    spec["description"] = _replace_names(spec["description"], world, pmap)
                ref = spec.get("x-ref")
                if isinstance(ref, str) and "." in ref:
                    ref_app, coll = ref.split(".", 1)
                    spec["x-ref"] = f"{world.app_map.get(ref_app, ref_app)}.{coll}"
                new_props[pmap.get(k, k)] = spec
            if props:
                params["properties"] = new_props
            if params.get("required"):
                params["required"] = [pmap.get(k, k) for k in params["required"]]
            if params.get("x-one-of"):
                params["x-one-of"] = [[pmap.get(k, k) for k in g] for g in params["x-one-of"]]
    return out
