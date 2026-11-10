"""Round 17: the numeric condition of a request ("vàng bán ra trên 124 triệu thì A, không thì B") decided from the
tool results, so the agent can be told which branch applies (agent/rules.py threshold_hint).

it12 picks the wrong branch of such requests often (dev: 4 of 6 wrong; public: 5 to 6 of 17 by reading the replayed
answers): the comparison of a spoken amount ("trăm hai ba triệu", "hai mốt nghìn rưỡi") with a number in a result is
the hard part, not the request. Only what can be decided without doubt is decided: one comparator, one threshold
whose spoken form parses, a unit that names the kind of value, and result values of that kind that all fall on the
same side.
"""
from __future__ import annotations

import re
import unicodedata

_DIG = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6,
        "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9}
_SCALE = {"tỷ": 10 ** 9, "tỉ": 10 ** 9, "triệu": 10 ** 6, "nghìn": 1000, "ngàn": 1000, "k": 1000}
_UNIT_KIND = {"triệu": "money", "tỷ": "money", "tỉ": "money", "nghìn": "money", "ngàn": "money", "k": "money",
              "đồng": "money", "tiếng": "minutes", "phút": "minutes", "cân": "kg", "ký": "kg", "kg": "kg",
              "số": "kwh", "kwh": "kwh", "độ": "degree", "điểm": "points"}
KEYS = {"money": ("price", "sell", "buy", "balance", "amount", "total", "cost", "fare", "avg_price"),
        "minutes": ("time_min", "minutes", "duration_min", "eta_min"),
        "kg": ("stock",), "kwh": ("kwh", "usage_kwh", "total_kwh", "value"),
        "degree": ("temperature", "temp_max", "temp_min", "temp"), "points": ("points",)}
ABOVE = ("trên", "hơn", "quá", "vượt", "vượt quá", "cao hơn", "nhiều hơn", "lên quá")
BELOW = ("dưới", "ít hơn", "thấp hơn", "chưa tới", "chưa đến", "không tới", "không đến")
_COMP = re.compile(r"(?<![\w])(lên quá|vượt quá|cao hơn|nhiều hơn|thấp hơn|ít hơn|chưa tới|chưa đến|không tới|"
                   r"không đến|trên|dưới|quá|vượt|hơn)\s+(?P<num>[^,.;!?]{1,40}?)\s+thì\b", re.I)
_ELSE = re.compile(r"(?:^|[,.;]|\s)(?:còn\s+)?(?:không|chưa tới|chưa đến|ngược lại|nếu không|chưa)\s+thì\b"
                   r"|(?:^|[,.;]|\s)còn\s+không\b|(?:^|[,.;]|\s)không\s+thì\b"
                   r"|(?:^|[,.;]|\s)còn\s+(?:đủ|dư|thừa|thiếu|cao hơn|thấp hơn|nhiều hơn|ít hơn)\s+thì\b", re.I)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").lower()


def _small(words: list[str]) -> int | None:
    """A number below 1000 said in words, the spoken shortcuts included ("trăm hai ba" = 123, "hai mốt" = 21,
    "sáu lăm" = 65, "sáu chục" = 60)."""
    if not words:
        return None
    w = list(words)
    total = 0
    if "trăm" in w:
        i = w.index("trăm")
        head = w[:i]
        hundreds = 1 if not head else (_DIG.get(head[0]) if len(head) == 1 else None)
        if hundreds is None:
            return None
        total, w = hundreds * 100, w[i + 1:]
        if w and w[0] in ("linh", "lẻ"):
            w = w[1:]
            return total + (_DIG.get(w[0], 0) if len(w) == 1 else 0) if len(w) <= 1 else None
        if len(w) == 1 and w[0] in _DIG:          # "trăm hai" = 120
            return total + _DIG[w[0]] * 10
        if len(w) == 2 and all(x in _DIG for x in w):   # "trăm hai ba" = 123
            return total + _DIG[w[0]] * 10 + _DIG[w[1]]
    if not w:
        return total
    if w[0] == "mười":
        rest = w[1:]
        if len(rest) > 1 or (rest and rest[0] not in _DIG):
            return None
        return total + 10 + (_DIG[rest[0]] if rest else 0)
    if len(w) >= 2 and w[0] in _DIG and w[1] in ("mươi", "chục"):
        rest = w[2:]
        if len(rest) > 1 or (rest and rest[0] not in _DIG):
            return None
        return total + _DIG[w[0]] * 10 + (_DIG[rest[0]] if rest else 0)
    if len(w) == 2 and all(x in _DIG for x in w):      # "hai mốt" = 21, "sáu lăm" = 65
        return total + _DIG[w[0]] * 10 + _DIG[w[1]]
    if len(w) == 1 and w[0] in _DIG:
        return total + _DIG[w[0]]
    return None


def spoken_amount(phrase: str) -> tuple[float, str] | None:
    """(value, kind) of a threshold phrase: "trăm hai ba triệu" -> (123e6, money), "hai mốt nghìn rưỡi" ->
    (21500, money), "một tiếng" -> (60, minutes), "131 triệu" -> (131e6, money), "triệu" -> (1e6, money).
    None when it does not parse or names no unit."""
    words = _norm(phrase).replace("%", " phần trăm").split()
    words = [x.strip("đ") if re.fullmatch(r"[\d.,]+đ", x) else x for x in words]
    unit_at = next((i for i, x in enumerate(words) if x in _UNIT_KIND), None)
    if unit_at is None:
        return None
    unit = words[unit_at]
    before, after = words[:unit_at], words[unit_at + 1:]
    kind = _UNIT_KIND[unit]
    if before and re.fullmatch(r"\d[\d.,]*", before[-1]) and len(before) == 1:
        raw = before[0]
        num = float(raw.replace(".", "").replace(",", "")) if re.fullmatch(r"\d{1,3}([.,]\d{3})+", raw) \
            else float(raw.replace(",", "."))
    elif not before:
        num = 1.0                                 # "trên triệu" = trên một triệu
    else:
        n = _small(before)
        if n is None:
            return None
        num = float(n)
    scale = _SCALE.get(unit, 1)
    if kind == "minutes" and unit == "tiếng":
        scale = 60
    value = num * scale
    if after:
        if after[0] == "rưỡi" and len(after) == 1:
            value += scale / 2
        elif len(after) == 1 and after[0] in _DIG and scale >= 1000:   # "một triệu hai" = 1.2 triệu
            value += _DIG[after[0]] * scale / 10
        elif not (len(after) <= 2 and set(after) <= {"đồng", "một", "lít", "lượng", "cổ", "phiếu"}):
            return None
    return value, kind


_THEN_END = re.compile(r"[.;!?]|,?\s+(?:rồi|xong|với lại|sau đó|còn|và)\s", re.I)


def condition_of(text: str, need_else: bool = True) -> dict | None:
    """The single numeric condition of a request that also says what to do otherwise:
    {"above": bool, "value": float, "kind": str, "then": str, "else": str, "said": str}."""
    t = text or ""
    found = list(_COMP.finditer(_norm(t)))
    if len(found) != 1:
        return None
    m = found[0]
    if re.search(r"\b(tổng|cộng|tất cả|mỗi|trung bình|cả hai|gộp)\b", _norm(t)[max(0, m.start() - 40):m.start()]):
        return None                               # a sum or an average: not a value read from one result
    amount = spoken_amount(m.group("num"))
    if amount is None:
        return None
    rest = t[m.end():]
    e = _ELSE.search(_norm(rest))
    if e:
        then, otherwise = rest[:e.start()], rest[e.end():]
    elif need_else or re.search(r"\bthì\b", _norm(rest)):  # another case the else words do not catch
        return None
    else:  # one case only ("dưới 132 triệu thì nhắc tôi"): the case ends with its clause, the rest is not in it
        end = _THEN_END.search(rest)
        then, otherwise = (rest[:end.start()] if end else rest), ""
    word = m.group(1).lower()
    # "trừ xong mà còn dưới hai cân": the value after an action of this request, not one read before it
    after = bool(re.search(r"\b(xong|sau khi|còn lại|rồi mà)\b", _norm(t)[max(0, m.start() - 40):m.start()]))
    return {"above": word in ABOVE or word in ("hơn",), "value": amount[0], "kind": amount[1],
            "then": then.strip(" ,."), "else": otherwise.strip(" ,."), "one_case": e is None,
            "said": t[m.start():m.end()].strip(), "after_action": after, "text": t}


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", _norm(s)).replace("đ", "d")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def values_of(result, kind: str, text: str) -> list[tuple[str, float]]:
    """(key, value) of the result fields of that kind. An item with a name or a symbol (an account, a stock, a recipe)
    counts only when the request speaks of it; in a list, the items of the type the request names (gold ring, RON 95,
    electricity) and, when one is named, of the provider it names; "bán ra" / "mua vào" pick sell / buy."""
    keys = KEYS.get(kind, ())
    folded = _fold(text)
    out: list[tuple[str, float]] = []

    def walk(obj):
        if isinstance(obj, dict):
            if (isinstance(obj.get("name"), str) or isinstance(obj.get("symbol"), str)) \
                    and any(k in obj for k in keys) and not name_in_text(obj, folded):
                return                            # a named item the request does not speak of
            for k, v in obj.items():
                if k in keys and isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.append((k, float(v)))
                elif isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(obj, list):
            typed = [x for x in obj if isinstance(x, dict) and isinstance(x.get("type"), str)]
            said = [x for x in typed if any(a in folded.split() or a in folded
                                            for a in _TYPE_WORDS.get(x["type"], (_fold(x["type"]),)))]
            if typed and said:
                obj = said
            providers = [x for x in obj if isinstance(x, dict) and isinstance(x.get("provider"), str)
                         and name_in_text({"provider": x["provider"]}, folded)]
            for x in (providers or obj):
                walk(x)
    walk(result)
    if "ban ra" in folded or " ban " in f" {folded} ":
        out = [x for x in out if x[0] != "buy"] or out
    elif "mua vao" in folded:
        out = [x for x in out if x[0] != "sell"] or out
    return out


_TYPE_WORDS = {"ring": ("nhan",), "sjc": ("sjc",), "ron95": ("95",), "e5": ("e5", "92"), "diesel": ("dau", "diesel"),
               "electricity": ("tien dien", "hoa don dien"), "water": ("tien nuoc", "hoa don nuoc"),
               "internet": ("internet", "tien mang", "wifi"), "tv": ("truyen hinh",), "phone": ("dien thoai",)}


def name_in_text(item: dict, folded: str) -> bool:
    """A named item (an account, a stock, a recipe, a bill provider) is the one the request speaks of: its symbol, its
    full name or the last two or more words of its name are in the request."""
    sym = item.get("symbol")
    if isinstance(sym, str) and sym and _fold(sym) in folded.split():
        return True
    name = item.get("name") or item.get("provider")
    if not isinstance(name, str):
        return False
    words = [w for w in _fold(name).split() if w not in ("tai", "khoan", "cua", "va")]
    return any(len(words) - i >= 2 and " ".join(words[i:]) in folded for i in range(len(words))) or \
        (len(words) == 1 and words[0] in folded.split())


def candidates(condition: dict, result) -> list[tuple[str, float]]:
    """The values of the condition's kind in `result`, within a factor 4 of the threshold."""
    return [(k, v) for k, v in values_of(result, condition["kind"], condition.get("text", ""))
            if v > 0 and condition["value"] / 4 <= v <= condition["value"] * 4]


def decide(condition: dict, result) -> tuple[bool, list[tuple[str, float]]] | None:
    """True / False when every candidate value in `result` is on the same side of the threshold (strictly above /
    below: "trên 121 triệu" is false at 121 triệu); None when there is no candidate or they disagree."""
    vals = candidates(condition, result)
    if not vals:
        return None
    sides = {(v > condition["value"]) if condition["above"] else (v < condition["value"]) for _, v in vals}
    if len(sides) != 1:
        return None
    return sides.pop(), vals


# the writes each case of a request asks for, from its verbs (a call of a tool both cases name is never blocked)
_BRANCH_TOOLS = (
    (r"\bnhắc\b|báo thức", ("reminders.create", "alarm.create")),
    (r"\b(chuyển|trích|góp|gửi\s+\S+\s+\S*\s*triệu|nạp cho)\b", ("banking.transfer", "ewallet.transfer",
                                                                   "ewallet.topup")),
    (r"\bbãi\b|gửi xe|đỗ xe", ("parking.reserve",)),
    (r"danh sách mua", ("shopping_list.add",)),
    (r"\bvé\b", ("event_tickets.book", "train_bus_tickets.book", "flights.book")),
    (r"\blưu\b", ("recipes.save",)),
    (r"\b(mở|bật)\b.*\b(kênh|vov|vtv|htv|nhạc|bài)\b|\bvov\d|\bvtv\d", ("tv.tune", "music.play", "radio.play")),
    (r"cổ phiếu|\bcổ\b", ("stocks.place_order",)),
    (r"tự động|autopay", ("bill_payment.schedule_autopay",)),
    (r"chế độ|vắng nhà|ở nhà", ("home_security.arm", "home_security.disarm")),
    (r"\b(đặt thêm|mua thêm|đặt mua|bỏ giỏ|vào giỏ)\b", ("grocery.add_to_cart", "grocery.checkout", "pantry.add")),
    (r"\bgiao việc\b", ("household_chores.assign",)),
)


_NUMBER_WORD = set(_DIG) | {"mười", "mươi", "chục", "trăm", "linh", "lẻ"}


def amounts_in(text: str) -> set[float]:
    """Every money amount said in `text` ("chuyển sáu trăm bốn chục nghìn đi taxi" -> {640000.0}): the longest run
    of number words (or one numeral) before a money unit that `spoken_amount` reads."""
    words = _norm(text).replace(",", " ").split()
    out: set[float] = set()
    for i, w in enumerate(words):
        if w not in _SCALE:
            continue
        j = i
        while j > 0 and i - j < 6 and (words[j - 1] in _NUMBER_WORD or re.fullmatch(r"\d[\d.]*", words[j - 1])):
            j -= 1
        tail = words[i + 1:i + 2] if words[i + 1:i + 2] == ["rưỡi"] else []
        for k in range(j, i):           # longest first
            got = spoken_amount(" ".join(words[k:i + 1] + tail))
            if got and got[1] == "money":
                out.add(got[0])
                break
    return out


def branch_tools(part: str) -> set[str]:
    """The tools a case of the request names by its verbs."""
    text = _norm(part)
    return {t for pattern, tools in _BRANCH_TOOLS if re.search(pattern, text) for t in tools}
