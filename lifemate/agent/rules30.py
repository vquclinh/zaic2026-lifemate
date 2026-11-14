"""Round 30 rule families: conventions read from the organiser data (train labels, the history turns of train and
public, which carry the organisers' own calls and results, and the released tool code), checked on all 1,545 train
answers. Mixed into `Rules` (agent/rules.py); every family is a switch of `agent.rules` like the others.

The data comes from three generator batches with their own argument habits. The batch is read from the context alone
(no ID is needed), see `data_batch`:

    batch  context                                                       train answers it fits
    seq    current_time 09:00 in September / October                     414 / 429 (15 at other hours)
    rand   any other time outside November, or an app outside the        710 / 716
           first batch's set
    early  the rest (November, any hour, the first batch's apps)         400 / 400

    family            what happens                                               evidence
    day_filter        "rand" batch: calendar.list_events without a date while    history turns (organiser calls) of the
                      the request names exactly one day (hôm nay / mai /         rand batch date the listing in 88 of
                      thứ năm / ngày 12) gets date_from = date_to = that day     99; final labels: 9 dated, 3 not (the
                      (run)                                                      day word was about something else);
                                                                                 the model never dates it
    route_number      public_transit.next_departures with route "Tuyến 32" ->    catalog: "Tên hoặc số tuyến, ví dụ
                      "32" (run)                                                 32"; history: route '32'
    sell_held         stocks.place_order selling a symbol the portfolio shown    the app turns it down ("không đủ cổ
                      so far does not hold: not run, once, with the held         phiếu"); public: 1. OFF by default
                      symbols (block)                                            since round 32 (the model then sold
                                                                                 another wrong symbol)
    wallet_short      an e-wallet payment / transfer / top-up above the wallet   the app turns it down ("số dư ví không
                      balance a result showed: not run, once, with the balance   đủ"); public: 1. OFF by default since
                                                                                 round 32 (the model then paid
                                                                                 another wrong amount)
    id_kind           an ID argument whose collection (catalog x-ref) has IDs    the app turns it down; public: 2
                      of another kind (acc_ vs ben_, mail_ vs draft_): not run,  (a beneficiary as account_id, a draft
                      once, with the IDs of the right kind (block)               read as an email)
    cart_only         a checkout with nothing put in the cart in this turn or    the app turns it down ("giỏ hàng đang
                      the history and no ordering word said: not run, once       trống"); public: 1
    servings_unsaid   recipes.search with servings while nothing said gives a    history: 4 / 4 searches with servings
                      number of people (or "cả nhà"): servings dropped (run)     say "N người"; public: 2
    near_seq          "seq" batch: maps.search_place without `near` (run)        train labels 5 / 5, history 12 / 13
    meeting_contacts  "rand" batch: a video-meeting call while the request       train labels 4 / 4 read the contacts
                      names a person met ("họp với chị X", "phòng có con X")     in the turn; unseen: 3 answers missed
                      and this turn read no contact: contacts.search {} first    it. Not for a join of a meeting the
                      (insert)                                                   history listed (gold joins directly)
    bus_not_train     train_bus_tickets.search type=train when the request says  history: type follows the words said;
                      a coach ("xe") and nothing like "tàu": type=bus (run)      public: 1 (empty train search)
    flight_code       flights.search with an airport code that is not a real     the flight app knows the IATA codes;
                      Vietnamese airport code ("QNH" for Quy Nhơn) gets the      public: 1 (three empty searches with
                      code of the one city of that list the request names (run) "QNH")
"""
from __future__ import annotations

import json
import re
from datetime import date, timedelta


RULE_NAMES_30 = ("day_filter", "route_number", "sell_held", "wallet_short", "id_kind", "cart_only",
                 "servings_unsaid", "near_seq", "meeting_contacts", "bus_not_train", "flight_code")

# apps of the first generator batch (train 1-427, public 2-173)
EARLY_APPS = frozenset(("alarm", "banking", "bill_payment", "calendar", "chat_ott", "contacts", "ewallet", "flights",
                        "food_delivery", "fuel_price", "gold_price", "medication", "music", "phone", "reminders",
                        "ride_hailing", "smart_home", "sms", "tv", "weather"))


def data_batch(context: dict | None) -> str | None:
    """"seq", "rand" or "early" from the sample context, None without a time.

    >>> data_batch({"current_time": "2026-10-02T09:00:00+07:00", "installed_apps": {"calendar": {}}})
    'seq'
    >>> data_batch({"current_time": "2026-12-02T17:40:00+07:00", "installed_apps": {"calendar": {}}})
    'rand'
    >>> data_batch({"current_time": "2026-11-12T17:40:00+07:00", "installed_apps": {"calendar": {}}})
    'early'
    >>> data_batch({"current_time": "2026-11-12T17:40:00+07:00", "installed_apps": {"stocks": {}}})
    'rand'
    """
    t = str((context or {}).get("current_time") or "")
    if len(t) < 16:
        return None
    if t[11:16] == "09:00" and t[5:7] in ("09", "10"):
        return "seq"
    apps = set((context or {}).get("installed_apps") or {})
    if t[5:7] != "11" or not apps <= EARLY_APPS:
        return "rand"
    return "early"


# --- day_filter -----------------------------------------------------------------------------------------------------
_TODAY = re.compile(r"\b(?:hôm|bữa|sáng|trưa|chiều|tối|đêm)\s+(?:nay|ni)\b", re.I)
_PERSON_BEFORE = re.compile(r"(?:chị|anh|em|cô|bạn|con|bé|với|cho|gọi|nhắn)\s*$", re.I)
_NEXT_WEEK = re.compile(r"tuần\s+(?:sau|tới)", re.I)
_WEEKDAY_NAMES = {"hai": 0, "ba": 1, "tư": 2, "năm": 3, "sáu": 4, "bảy": 5}
_WEEKDAY_SAID = re.compile(r"\bthứ\s+(hai|ba|tư|năm|sáu|bảy)\b(?!\s+(?:lần|tầng|hạng|tự|người))|\b(chủ\s+nhật)\b", re.I)
_DAY_WORDS_OFF = re.compile(r"\bmỗi ngày\b|hằng ngày|hàng ngày|cuối tuần|\bmốt\b|ngày kia|hôm qua|bữa qua|"
                            r"mấy (?:ngày|bữa|hôm)|\bngày nào\b", re.I)
_WEEK_SAID = re.compile(r"\btuần\s+(?:này|ni|sau|tới)\b", re.I)


def _tomorrow_said(text: str) -> bool:
    """"mai" as a day ("mai cô khám răng", "sáng mai"), not a name ("Mai Anh", "chị Mai")."""
    for m in re.finditer(r"\b[Mm]ai\b", text):
        after = text[m.end():m.end() + 12]
        if re.match(r"\s+[A-ZĐ]", after):  # "Mai Anh"
            continue
        if m.group(0) == "Mai" and m.start() > 0 and not re.search(r"[.!?]\s*$", text[:m.start()]):
            continue  # a capital "Mai" inside a sentence is a name
        if _PERSON_BEFORE.search(text[max(0, m.start() - 8):m.start()]) and m.group(0) == "Mai":
            continue
        if re.search(r"(?:chị|anh|em|cô|bạn|con|với)\s+$", text[max(0, m.start() - 6):m.start()]) \
                and re.match(r"\s+(?:ơi|nhé|nha|với)\b", after):
            continue  # "chị mai ơi"
        return True
    return False


def named_days(text: str, today: date, days_of_month, resolve_day) -> set[date]:
    """The calendar days the request names (today, tomorrow, a weekday, a day of the month)."""
    out: set[date] = set()
    if _TODAY.search(text):
        out.add(today)
    if _tomorrow_said(text):
        out.add(today + timedelta(days=1))
    shift = 7 if _NEXT_WEEK.search(text) else 0
    for m in _WEEKDAY_SAID.finditer(text.lower()):
        wd = 6 if m.group(2) else _WEEKDAY_NAMES[m.group(1)]
        if shift:
            monday = today - timedelta(days=today.weekday()) + timedelta(days=7)
            out.add(monday + timedelta(days=wd))
        else:
            ahead = (wd - today.weekday()) % 7
            out.add(today + timedelta(days=ahead))
    for d, mo in days_of_month(text):
        day = resolve_day(d, mo, today)
        if day is not None:
            out.add(day)
    return out


def one_named_day(text: str, today: date, days_of_month, resolve_day) -> date | None:
    """The one day the request names, None when it names none, several, or a span ("mỗi ngày", "cuối tuần")."""
    if _DAY_WORDS_OFF.search(text) or (_WEEK_SAID.search(text) and not _WEEKDAY_SAID.search(text.lower())):
        return None  # a span ("tuần này", "mỗi ngày"), not one day
    if len(_WEEKDAY_SAID.findall(text.lower())) > 1:
        return None  # round 32: "chủ nhật này hay chủ nhật sau", "thứ hai hoặc thứ ba": a choice, not one day
    days = named_days(text, today, days_of_month, resolve_day)
    return next(iter(days)) if len(days) == 1 else None


# --- other helpers --------------------------------------------------------------------------------------------------
_ROUTE_PREFIX = re.compile(r"^\s*(?:tuyến|tuyen|xe buýt|xe bus|buýt|bus|số)\s+(?:số\s+)?", re.I)
_COUNT = r"(?:\d+|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười|mười\s+\w+|chục|vài|mấy)"
_PEOPLE = re.compile(r"\bngười\b|\bsuất\b|\bphần ăn\b|cả nhà|gia đình|nhà (?:mình|tôi|em|anh|chị)\s+(?:có\s+)?\S+\s+đứa|"
                     r"\bkhẩu phần\b|"
                     # round 32: a count of people said another way ("hai vợ chồng", "ba mẹ con", "hai đứa nhỏ",
                     # "3 khách", "nấu cho bốn")
                     rf"\b{_COUNT}\s+(?:vợ chồng|mẹ con|bố con|ba con|cha con|anh em|chị em|bà cháu|ông cháu|đứa|bé|cháu|"
                     r"khách|mạng|miệng ăn|thành viên)\b|"
                     rf"\b(?:cho|đủ|đãi)\s+{_COUNT}\s*(?:$|[,.!?]|\b(?:ăn|thôi|nhé|nha|nhá|ạ)\b)", re.I)
_ORDER_SAID = re.compile(r"\bđặt\b|\bchốt\b|\bmua\b|thanh toán|\bgiao\b|order|check ?out|\bship\b", re.I)
_MEET_PERSON = re.compile(r"(?:họp|gặp|nói chuyện|meeting|gọi video|call)\s+(?:online\s+|trực tuyến\s+|trên mạng\s+)?"
                          r"với\s+(?:(?:thầy|cô|chị|anh|em|con|bạn|ông|bà|chú|bác|sếp|mr\.?|mrs\.?|ms\.?)\s+)?[A-ZĐ]\w*"
                          r"|(?:phòng|cuộc họp|họp)\s+có\s+(?:(?:thầy|cô|chị|anh|em|con|bạn|ông|bà|chú|bác)\s+)?[A-ZĐ]\w*"
                          r"|\bhẹn\s+(?:(?:thầy|cô|chị|anh|em|con|bạn|ông|bà|chú|bác)\s+)?[A-ZĐ]\w*\s+(?:họp|gặp)")
_TRAIN_WORD = re.compile(r"\btàu\b|\btầu\b|hoả|hỏa|\bga\b|\bSE\d|\bSJ\d|\bLP\d|\bSC\d|xe lửa|đường sắt", re.I)
# round 32: a ride to or from the station is not the coach ("gọi xe ra bến", "bắt xe tới bến")
_RIDE_WORDS = re.compile(r"\b(?:gọi|bắt|book|đặt)\s+(?:một\s+|cái\s+|chiếc\s+)?xe\b(?!\s+(?:khách|giường|limousine|"
                         r"đi\s+(?!ra|tới|đến)))|\bxe\s+(?:ra|tới|đến|lên|về)\s+(?:bến|ga|trạm)\b", re.I)
_COACH_WORD = re.compile(r"\bxe\b(?!\s+(?:máy|ôm|đạp|hơi|bốn|4|bảy|7|ô tô|taxi|công nghệ))", re.I)
_ID_VALUE = re.compile(r"^([a-z]+(?:_[a-z]+)*)_\d+$")
# round 32: capitalised words after "họp với" that name no contact: groups, companies, family members, apps
_NOT_A_CONTACT = re.compile(r"(?:Ban|Phòng|Bộ|Công|Cty|Team|Nhóm|Khối|Sở|Trung|Đội|Lớp|Tổ|Hội|Khách|Đối|Đoàn|Viện|Trường|"
                            r"Mẹ|Má|Bố|Ba|Cha|Tía|Ông|Bà|Vợ|Chồng|Con|Zalo|Zoom|Google|Teams|Meet|Skype|Messenger|"
                            r"Facebook|Viber)\b")
_TITLE_NAME = re.compile(r"((?:thầy|cô|chị|anh|em|con|bạn|ông|bà|chú|bác|sếp|mr\.?|mrs\.?|ms\.?)\s+)?([A-ZĐ]\w*)\s*$")


def meet_person_said(text: str) -> bool:
    """A person met is named ("họp với chị Lan", "phòng có anh Tuấn"); not "họp với Ban giám đốc", "nói chuyện với
    Mẹ", "họp với Phòng Kế toán", "gọi video với Zalo". A title before the name keeps it ("chị Ba", "bác Tư")."""
    for m in _MEET_PERSON.finditer(text):
        head = re.sub(r"\s+(?:họp|gặp)$", "", m.group(0))
        tn = _TITLE_NAME.search(head)
        if tn is None or tn.group(1) or not _NOT_A_CONTACT.match(tn.group(2)):
            return True
    return False


# Vietnamese airports (IATA) and how their cities are said
AIRPORT_CODES = {"SGN": ("sài gòn", "hồ chí minh", "tp.hcm", "tân sơn nhất"), "HAN": ("hà nội", "nội bài"),
                 "DAD": ("đà nẵng",), "HUI": ("huế", "phú bài"), "VCA": ("cần thơ",), "DLI": ("đà lạt", "liên khương"),
                 "UIH": ("quy nhơn", "phù cát"), "PQC": ("phú quốc",), "CXR": ("nha trang", "cam ranh"),
                 "VDH": ("đồng hới", "quảng bình"), "HPH": ("hải phòng", "cát bi"), "VII": ("vinh",),
                 "THD": ("thanh hoá", "thanh hóa", "thọ xuân"), "VCL": ("chu lai",), "TBB": ("tuy hoà", "tuy hòa"),
                 "PXU": ("pleiku",), "BMV": ("buôn ma thuột",), "VCS": ("côn đảo",), "VKG": ("rạch giá",),
                 "CAH": ("cà mau",), "DIN": ("điện biên",), "VDO": ("vân đồn",)}


def airport_codes_said(text: str) -> set[str]:
    t = " " + " ".join(text.lower().split()) + " "
    return {code for code, names in AIRPORT_CODES.items()
            if any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", t) for n in names)}


def id_prefix(value) -> str | None:
    m = _ID_VALUE.match(str(value)) if isinstance(value, str) else None
    return m.group(1) if m else None


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class Round30Rules:
    """Mixed into `Rules`; uses its catalog, enabled set, text, now, history and turn log."""

    def _init30(self, sample: dict) -> None:
        self.batch = data_batch(sample.get("context"))
        self.collections: dict[str, set[str]] = {}  # "app.key" -> IDs of the items of that list in results
        self.foreign_ids: dict[str, str] = {}  # ID -> "app.key" it was seen in
        self.held: set[str] | None = None  # sell_held: symbols of the last portfolio shown
        self.wallet_balance: float | None = None  # wallet_short: the last wallet balance shown
        self.cart_added = False  # cart_only
        self.contacts_read = False  # meeting_contacts
        self.fired30: set[str] = set()  # block / insert families told once
        for turn in self.history:
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                self._record30(c.get("name", ""), c.get("arguments") or {}, r)
        # meeting_contacts: gold reads the contacts again in the turn even when the history did (1 of 1), and joins a
        # meeting the history listed without reading them (1 of 1)
        self.contacts_read = False
        self.meetings_listed = "video_meeting.list_meetings" in self.history_names

    def _record30(self, name: str, args: dict, result) -> None:
        app = name.split(".")[0]
        if name.endswith(".add_to_cart"):
            self.cart_added = True
        if name == "contacts.search":
            self.contacts_read = True
        if not isinstance(result, dict) or result.get("done") is False:
            return
        for key, value in result.items():
            items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
            ids = {str(i["id"]) for i in items if isinstance(i, dict) and isinstance(i.get("id"), str)}
            if ids:
                self.collections.setdefault(f"{app}.{key}", set()).update(ids)
                for i in ids:
                    self.foreign_ids.setdefault(i, f"{app}.{key}")
        if name == "stocks.get_portfolio" and isinstance(result.get("holdings"), list):
            self.held = {str(h.get("symbol")).upper() for h in result["holdings"] if isinstance(h, dict)}
        if app == "ewallet" and _num(result.get("balance")) is not None:
            self.wallet_balance = result["balance"]

    def _once30(self, family: str) -> bool:
        if family in self.fired30:
            return False
        self.fired30.add(family)
        return True

    def round30(self, call, name, args, is_ask, target):
        for rule in (self._id_kind, self._sell_held, self._wallet_short, self._cart_only, self._meeting_contacts,
                     self._fix30):
            act = rule(call, name, args, is_ask, target)
            if act is not None:
                return act
        return None

    # -- blocks ------------------------------------------------------------------------------------------------------
    def _id_kind(self, call, name, args, is_ask, target):
        if "id_kind" not in self.enabled or is_ask:
            return None
        for param, coll in self.catalog.ref_params(name).items():
            value = args.get(param)
            known = self.collections.get(coll) or set()
            pre = id_prefix(value)
            if not known or pre is None or value in known:
                continue
            kinds = {id_prefix(k) for k in known} - {None}
            seen_in = self.foreign_ids.get(value)
            if pre in kinds or seen_in is None or seen_in == coll:
                continue
            if not self._once30(f"id_kind:{param}"):
                return None
            return self._block30("id_kind", {"param": param, "value": value, "collection": coll},
                                 f"not executed: {param} {json.dumps(value)} is an ID of {seen_in}, not of {coll}. "
                                 f"IDs of {coll} shown so far: {', '.join(sorted(known))}.")
        return None

    def _sell_held(self, call, name, args, is_ask, target):
        if "sell_held" not in self.enabled or is_ask or name != "stocks.place_order" or args.get("side") != "sell" \
                or not self.held:
            return None
        sym = str(args.get("symbol") or "").strip().upper()
        if not sym or sym in self.held or not self._once30("sell_held"):
            return None
        return self._block30("sell_held", {"symbol": sym},
                             f"not executed: the portfolio holds no {sym}; it holds {', '.join(sorted(self.held))}. "
                             "Sell one of those symbols.")

    def _wallet_short(self, call, name, args, is_ask, target):
        if "wallet_short" not in self.enabled or is_ask or not name.startswith("ewallet.") \
                or not self._is(name, "write") or self.wallet_balance is None:
            return None
        amount = _num(args.get("amount"))
        if amount is None or amount <= self.wallet_balance or not self._once30("wallet_short"):
            return None
        return self._block30("wallet_short", {"amount": amount, "balance": self.wallet_balance},
                             f"not executed: the wallet balance is {self.wallet_balance:,.0f}, less than {amount:,.0f}. "
                             "Follow what the request says to do when the wallet is short.")

    def _cart_only(self, call, name, args, is_ask, target):
        if "cart_only" not in self.enabled or is_ask or not name.endswith(".checkout") or self.cart_added \
                or f"{name.split('.')[0]}.add_to_cart" not in self.catalog.tools or _ORDER_SAID.search(self.text):
            return None
        if not self._once30("cart_only"):
            return None
        return self._block30("cart_only", {}, "not executed: nothing was put in the cart and the request does not ask "
                                              "to place an order. Search the products and add them to the cart.")

    def _block30(self, family, note, feedback):
        from .rules import RuleAction
        return RuleAction(family, "block", note=note, feedback=feedback)

    # -- insert ------------------------------------------------------------------------------------------------------
    def _meeting_contacts(self, call, name, args, is_ask, target):
        if "meeting_contacts" not in self.enabled or self.batch != "rand" or self.contacts_read \
                or not str(target or "").startswith("video_meeting.") or "contacts.search" not in self.catalog.tools:
            return None
        if target == "video_meeting.join" and self.meetings_listed:
            return None
        if not meet_person_said(self.text) or not self._once30("meeting_contacts"):
            return None
        from .rules import RuleAction
        return RuleAction("meeting_contacts", "insert", call={"name": "contacts.search", "arguments": {}},
                          note={"before": target})

    # -- argument fixes (run) ----------------------------------------------------------------------------------------
    def _fix30(self, call, name, args, is_ask, target):
        if is_ask:
            return None
        new, families = dict(args), []
        if "day_filter" in self.enabled and name == "calendar.list_events" and self.batch == "rand" \
                and self.now is not None and not any(args.get(k) for k in ("date_from", "date_to", "date")) \
                and {"date_from", "date_to"} <= set(self.catalog.param_names(name)):
            from .rules import days_of_month, resolve_day
            day = one_named_day(self.text, self.now.date(), days_of_month, resolve_day)
            if day is not None:
                new["date_from"] = new["date_to"] = day.isoformat()
                families.append("day_filter")
        if "route_number" in self.enabled and name == "public_transit.next_departures" \
                and isinstance(args.get("route"), str):
            route = _ROUTE_PREFIX.sub("", args["route"]).strip()
            if route and route != args["route"] and re.fullmatch(r"[0-9A-Za-z]{1,5}", route):
                new["route"] = route
                families.append("route_number")
        if "servings_unsaid" in self.enabled and name == "recipes.search" and args.get("servings") is not None:
            said = " ".join(self.user_history + [self.text])
            if not _PEOPLE.search(said):
                new.pop("servings")
                families.append("servings_unsaid")
        if "near_seq" in self.enabled and name == "maps.search_place" and self.batch == "seq" and args.get("near"):
            new.pop("near")
            families.append("near_seq")
        if "bus_not_train" in self.enabled and name == "train_bus_tickets.search" and args.get("type") == "train" \
                and _COACH_WORD.search(_RIDE_WORDS.sub(" ", self.text)) and not _TRAIN_WORD.search(self.text):
            new["type"] = "bus"
            families.append("bus_not_train")
        if "flight_code" in self.enabled and name == "flights.search":
            said = airport_codes_said(self.text)
            for key in ("origin", "destination"):
                v = args.get(key)
                if isinstance(v, str) and re.fullmatch(r"[A-Z]{3}", v) and v not in AIRPORT_CODES:
                    other = args.get("destination" if key == "origin" else "origin")
                    left = said - {other}
                    if len(left) == 1:
                        new[key] = next(iter(left))
                        families.append("flight_code")
        if not families:
            return None
        from .rules import RuleAction
        return RuleAction("+".join(families), "run", call={"name": name, "arguments": new},
                          note={"before": args})
