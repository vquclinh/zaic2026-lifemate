"""Text for synthetic speech (ASR round 15): what a TTS voice should SAY for a request written in the style of the
train references, and extra requests dense in what the recogniser gets wrong.

The references mix digits and words ("9 rưỡi sáng", "150k", "chuyển 2.500.000 cho chị Lan"), and that mixed text is
the training label. A TTS model needs every token as words, so `speakable(label, region, rng)` reads it out:

    integers          regional readings: 21 -> "hai mươi mốt" / "hăm mốt", 105 -> "một trăm lẻ năm" / "một trăm linh năm",
                      15 000 -> "mười lăm nghìn" / "mười lăm ngàn"
    long digit runs   phone numbers and account numbers digit by digit ("0903..." -> "không chín không ba ...")
    money             "150k" -> "một trăm năm mươi ca", "2.500.000" -> "hai triệu năm trăm nghìn", "2,5 triệu" -> "hai phẩy năm triệu"
    times, dates      "21:30" / "21h30" -> "hai mươi mốt giờ ba mươi", "15/11" -> "mười lăm tháng mười một"
    percent, decimals "50%" -> "năm mươi phần trăm", "36,5" -> "ba mươi sáu phẩy năm"
    codes             "VN123", "51A-123.45", "9A3" -> letters as Vietnamese say them, digits one by one
    Latin words       brands and English words used in Vietnamese ("Grab", "Shopee", "laptop") -> how they are said

`central(label, rng)` puts Huế/Quảng words into a request (gì -> chi, đâu -> mô, này -> ni, vậy -> rứa, bây giờ ->
bây chừ); the label changes with it, since the words said change. `REGION_MARKERS` tags train recordings by the
words their transcripts use, to pick voice prompts of each region.

Every example here is invented.
"""
from __future__ import annotations

import random
import re

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]

# letters as Vietnamese speakers read them in codes, plates and abbreviations
LETTERS = {"a": "a", "b": "bê", "c": "xê", "d": "đê", "đ": "đê", "e": "e", "f": "ép", "g": "giê", "h": "hát", "i": "i",
           "j": "giây", "k": "ca", "l": "e lờ", "m": "em", "n": "en", "o": "o", "p": "pê", "q": "quy", "r": "e rờ",
           "s": "ét", "t": "tê", "u": "u", "v": "vê", "w": "vê kép", "x": "ích", "y": "i dài", "z": "dét"}

# Latin words of everyday Vietnamese speech (brands, apps, English loans), lower case -> how they are said.
LATIN = {
    "grab": "gráp", "shopee": "sốp pi", "lazada": "la da đa", "tiki": "ti ki", "sendo": "sen đô", "momo": "mô mô",
    "zalopay": "da lô pây", "zalo": "da lô", "vnpay": "vê en pây", "facebook": "phây búc", "messenger": "mét xen giơ",
    "youtube": "diu túp", "netflix": "nét phờ líc", "spotify": "sờ pô ti phai", "google": "gú gồ", "maps": "mép",
    "tiktok": "tích tóc", "instagram": "in sta gram", "gmail": "gờ meo", "email": "i meo", "iphone": "ai phôn",
    "samsung": "sam sung", "galaxy": "ga la xi", "macbook": "mác búc", "airpods": "e pót", "ipad": "ai pát",
    "highlands": "hai lừn", "coffee": "cà phê", "starbucks": "sờ ta bấc", "circle": "xơ cồ", "k": "ca",
    "lotte": "lốt te", "mart": "mát", "winmart": "uyn mát", "aeon": "ê on", "mall": "mon", "vincom": "vin com",
    "kfc": "ca ép xê", "lotteria": "lốt te ri a", "jollibee": "giô li bi", "pizza": "pi da", "hut": "hắt",
    "domino": "đô mi nô", "uniqlo": "iu ni clô", "zara": "da ra", "adidas": "a đi đát", "nike": "nai ki",
    "cgv": "xê giê vê", "galaxy cinema": "ga la xi xi nê ma", "cinema": "xi nê ma", "vietjet": "việt chét",
    "air": "e", "airlines": "e lai", "airways": "e quây", "bamboo": "bam bu", "futa": "phu ta", "express": "ếch pờ rét",
    "bus": "bớt", "be": "bi", "gojek": "gô giéc", "xanh sm": "xanh ét em", "techcombank": "tếch com banh",
    "vietcombank": "việt com banh", "vpbank": "vê pê banh", "mb": "em bê", "bank": "banh", "acb": "a xê bê",
    "pharmacity": "pha ma xi ti", "guardian": "ga đi ần", "watsons": "oát sơn", "gs25": "giê ét hai lăm",
    "laptop": "láp tóp", "voucher": "vau chơ", "meeting": "mít tinh", "deadline": "đét lai", "file": "phai",
    "link": "linh", "app": "áp", "online": "on lai", "offline": "óp lai", "wifi": "oai phai", "pass": "pát",
    "password": "pát quơ", "otp": "ô tê pê", "qr": "quy a", "code": "cốt", "ship": "síp", "shipper": "síp pơ",
    "order": "o đơ", "size": "sai", "combo": "com bô", "tour": "tua", "camera": "ca mê ra", "robot": "rô bốt",
    "remote": "ri mốt", "data": "đa ta", "gym": "dim", "yoga": "giô ga", "spa": "sì pa", "taxi": "tắc xi",
    "check": "chéc", "check in": "chéc in", "out": "ao", "booking": "búc kinh", "sale": "seo", "video": "vi đê ô",
    "call": "côn", "chat": "chát", "group": "grúp", "story": "sto ri", "playlist": "pờ lây lít", "album": "an bum",
    "podcast": "pót cát", "smart": "sờ mát", "tv": "ti vi", "home": "hôm", "office": "óp phít", "cafe": "ca phê",
    "menu": "mê nu", "buffet": "búp phê", "steak": "sờ tếch", "pasta": "pát ta", "salad": "sa lát", "sushi": "su si",
    "matcha": "mát cha", "latte": "la tê", "cappuccino": "ca pu chi nô", "milo": "mi lô",
    "coca": "cô ca", "cola": "cô la", "pepsi": "pép xi", "ok": "ô kê", "okay": "ô kê", "hello": "he lô", "vip": "víp",
    "vnm": "vê en em", "domino's": "đô mi nô", "gigabyte": "ghi ga bai", "megabyte": "mê ga bai", "gb": "ghi", "the coffee house": "đờ cóp phi hao", "katinat": "ca ti nát", "co.opmart": "cô óp mát", "acoustic": "ơ cu xtíc", "lofi": "lô phai", "chill": "chiu", "salon": "sa lông",
    "festival": "phét ti vồ", "concert": "con xợt", "liveshow": "lai sô", "show": "sô", "say hi": "sây hai", "fpt": "ép pê tê", "hpg": "hát pê giê", "vcb": "vê xê bê", "vn30": "vê en ba mươi",
}
# the longest keys first, so "galaxy cinema" wins over "galaxy"
_LATIN_KEYS = sorted(LATIN, key=len, reverse=True)

# words that mark a region in a transcript (to tag train recordings for voice prompts)
REGION_MARKERS = {
    "central": ("rứa", "mô", "răng", "chừ", "tê", "nớ", "hỉ", "giùm tui nghe", " nghe", "tui"),
    "south": ("nha", "nghen", "dùm", "hông", "nè", "tui", "ha", "vậy ta", "bữa nay"),
    "north": ("nhé", "nhỉ", "hộ", "ạ", "thế", "đấy", "nhá", "chứ"),
}


def region_of(text: str) -> str | None:
    """The region whose marker words a transcript uses most (central first: its words are the most specific)."""
    t = f" {text.lower()} "
    t = re.sub(r"[^\w\s]", " ", t)
    hits = {r: sum(1 for w in words if f" {w.strip()} " in t) for r, words in REGION_MARKERS.items()}
    if hits["central"] and any(f" {w} " in t for w in ("rứa", "mô", "răng", "chừ", "tê", "nớ", "hỉ")):
        return "central"
    best = max(hits, key=hits.get)
    return best if hits[best] else None


# ----------------------------------------------------------------------------------------------------------------
# numbers
# ----------------------------------------------------------------------------------------------------------------
def _below_100(n: int, region: str, rng: random.Random) -> str:
    if n < 10:
        return DIGITS[n]
    tens, unit = divmod(n, 10)
    if tens == 1:
        head = "mười"
        return head if unit == 0 else f"{head} {'lăm' if unit == 5 else DIGITS[unit]}"
    if unit == 0:
        return f"{DIGITS[tens]} mươi"
    if region == "south" and tens == 2 and rng.random() < 0.6:
        head = "hăm"
    elif region == "south" and tens == 3 and rng.random() < 0.3:
        head = "băm"
    elif rng.random() < 0.25:  # "hai mốt", "ba lăm": the "mươi" is often dropped
        head = DIGITS[tens]
    else:
        head = f"{DIGITS[tens]} mươi"
    if unit == 1:
        u = "mốt"
    elif unit == 4:
        u = "tư" if rng.random() < 0.7 else "bốn"
    elif unit == 5:
        u = "nhăm" if region == "south" and rng.random() < 0.3 else "lăm"
    else:
        u = DIGITS[unit]
    return f"{head} {u}"


def _below_1000(n: int, region: str, rng: random.Random, inner: bool) -> str:
    hundreds, rest = divmod(n, 100)
    if hundreds == 0 and not inner:
        return _below_100(rest, region, rng)
    head = f"{DIGITS[hundreds]} trăm"
    if rest == 0:
        return head
    if rest < 10:
        zero = "linh" if region == "north" and rng.random() < 0.6 else "lẻ"
        return f"{head} {zero} {DIGITS[rest]}"
    return f"{head} {_below_100(rest, region, rng)}"


def read_int(n: int, region: str = "north", rng: random.Random | None = None) -> str:
    """Vietnamese reading of a non-negative integer (up to the billions)."""
    rng = rng or random.Random(0)
    if n == 0:
        return "không"
    thousand = "ngàn" if region == "south" or (region == "central" and rng.random() < 0.5) else "nghìn"
    units = [("tỷ", 10 ** 9), ("triệu", 10 ** 6), (thousand, 10 ** 3)]
    parts, started = [], False
    for word, size in units:
        q, n = divmod(n, size)
        if q:
            parts.append(f"{read_int(q, region, rng) if q >= 1000 else _below_1000(q, region, rng, started)} {word}")
            started = True
    if n:
        parts.append(_below_1000(n, region, rng, started))
    return " ".join(parts)


def read_digits(s: str) -> str:
    return " ".join(DIGITS[int(c)] for c in s if c.isdigit())


def read_code(token: str) -> str:
    """'VN123' -> 'vê en một hai ba', '51A' -> 'năm một a' (digits one by one; separators dropped)."""
    out = []
    for ch in token.lower():
        if ch.isdigit():
            out.append(DIGITS[int(ch)])
        elif ch in LETTERS:
            out.append(LETTERS[ch])
    return " ".join(out)


# ----------------------------------------------------------------------------------------------------------------
# speakable
# ----------------------------------------------------------------------------------------------------------------
_TIME = re.compile(r"\b(\d{1,2})(?::|h)(\d{2})?\b|\b(\d{1,2})h\b", re.IGNORECASE)
_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b")
_PERCENT = re.compile(r"\b(\d+(?:[.,]\d+)?)\s?%")
_K = re.compile(r"\b(\d+(?:[.,]\d+)?)\s?k\b", re.IGNORECASE)
_GROUPED = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")
_DECIMAL = re.compile(r"\b(\d+)[.,](\d{1,2})\b")
_CODE = re.compile(r"\b(?=[\w.-]*\d)(?=[\w.-]*[A-Za-z])[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*\b")
_INT = re.compile(r"\b\d+\b")
_ACRONYM = re.compile(r"\b[A-Z]{1,5}\b")


def _num(text: str, region: str, rng: random.Random) -> str:
    """A number as said: digit by digit when it looks like a phone, account or long code, else as a quantity."""
    digits = text.replace(".", "")
    if len(digits) >= 7 and (digits.startswith("0") or len(digits) >= 9) and "." not in text:
        return read_digits(digits)
    if digits.startswith("0") and len(digits) > 1:
        return read_digits(digits)
    return read_int(int(digits), region, rng)


def _decimal(whole: str, frac: str, region: str, rng: random.Random) -> str:
    return f"{read_int(int(whole), region, rng)} phẩy {read_digits(frac) if frac.startswith('0') else read_int(int(frac), region, rng)}"


def latin_spoken(text: str) -> str:
    """Latin words (brands, English loans) replaced by how they are said; other words kept."""
    out = text
    for key in _LATIN_KEYS:
        out = re.sub(rf"(?<![\w]){re.escape(key)}(?![\w])", LATIN[key], out, flags=re.IGNORECASE)
    return out


def speakable(label: str, region: str = "north", rng: random.Random | None = None) -> str:
    """What a TTS voice should read for `label` (a request written like the train references)."""
    rng = rng or random.Random(0)
    t = label

    def time_sub(m):
        if m.group(3):
            return f"{read_int(int(m.group(3)), region, rng)} giờ"
        h, mi = int(m.group(1)), m.group(2)
        if h > 24:
            return m.group(0)
        if not mi or int(mi) == 0:
            return f"{read_int(h, region, rng)} giờ"
        if int(mi) == 30 and rng.random() < 0.3:
            return f"{read_int(h, region, rng)} giờ rưỡi"
        return f"{read_int(h, region, rng)} giờ {read_int(int(mi), region, rng)}"

    def date_sub(m):
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (1 <= d <= 31 and 1 <= mo <= 12):
            return m.group(0)
        s = f"{read_int(d, region, rng)} tháng {read_int(mo, region, rng)}"
        return s + (f" năm {read_int(int(y), region, rng)}" if y else "")

    t = _DATE.sub(date_sub, t)
    t = _TIME.sub(time_sub, t)
    t = _PERCENT.sub(lambda m: f"{_dec_or_int(m.group(1), region, rng)} phần trăm", t)
    t = _K.sub(lambda m: f"{_dec_or_int(m.group(1), region, rng)} ca", t)
    t = _CODE.sub(lambda m: read_code(m.group(0)), t)
    t = _GROUPED.sub(lambda m: read_int(int(m.group(0).replace(".", "")), region, rng), t)
    t = _DECIMAL.sub(lambda m: _decimal(m.group(1), m.group(2), region, rng), t)
    t = _INT.sub(lambda m: _num(m.group(0), region, rng), t)
    t = latin_spoken(t)
    t = _ACRONYM.sub(lambda m: read_code(m.group(0)), t)
    t = t.replace("&", " và ").replace("+", " cộng ").replace("@", " a còng ")
    return re.sub(r"\s+", " ", t).strip()


def _dec_or_int(s: str, region: str, rng: random.Random) -> str:
    if re.fullmatch(r"\d+[.,]\d+", s):
        whole, frac = re.split(r"[.,]", s)
        return _decimal(whole, frac, region, rng)
    return read_int(int(s), region, rng)


# ----------------------------------------------------------------------------------------------------------------
# central (Huế / Quảng) words
# ----------------------------------------------------------------------------------------------------------------
_CENTRAL = [
    (re.compile(r"\bbây giờ\b"), "bây chừ"),
    (re.compile(r"\bở đâu\b"), "ở mô"),
    (re.compile(r"\bđâu\b(?=[\s,.?!]*$)"), "mô"),
    (re.compile(r"\b(làm|cái|là|có) gì\b"), r"\1 chi"),
    (re.compile(r"\bgì(?=[\s,.?!]*$)"), "chi"),
    (re.compile(r"\b(vậy|thế)(?=[\s,.?!]*$)"), "rứa"),
    (re.compile(r"\btại sao\b"), "tại răng"),
    (re.compile(r"(?<=\w )(này)\b(?! ơi)"), "ni"),
    (re.compile(r"(?<=\w )(kia)\b"), "tê"),
    (re.compile(r"\b(tôi|mình)\b"), "tui"),
]


def central(label: str, rng: random.Random, p: float = 0.7) -> str:
    """Huế / Quảng wording of a request: each rule applies with probability `p` (a capital first letter is kept)."""
    out = label
    for pattern, repl in _CENTRAL:
        if rng.random() < p:
            def sub(m, repl=repl):
                new = m.expand(repl)
                return new[:1].upper() + new[1:] if m.group(0)[:1].isupper() else new
            out = re.sub(pattern.pattern, sub, out, flags=re.IGNORECASE)
    return out


# ----------------------------------------------------------------------------------------------------------------
# groups (for the stats of a corpus)
# ----------------------------------------------------------------------------------------------------------------
_TIME_WORDS = re.compile(r"\b(giờ|phút|rưỡi|sáng|trưa|chiều|tối|ngày|tháng|thứ|mai|tuần|chủ nhật)\b", re.IGNORECASE)
_NUM_WORDS = re.compile(r"\b(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mươi|trăm|nghìn|ngàn|triệu|lăm|mốt|tư)\b")
_DIALECT = re.compile(r"\b(rứa|mô|ni|răng|chừ|tê|nớ|hỉ|chi)\b")


def groups(label: str) -> list[str]:
    g = []
    if re.search(r"\d", label) or _NUM_WORDS.search(label.lower()):
        g.append("number")
    if _TIME_WORDS.search(label):
        g.append("time")
    words = re.sub(r"[^\w\s]", " ", label).split()
    if any(w[:1].isupper() for w in words[1:]):
        g.append("name")
    low = f" {label.lower()} "
    if any(re.search(rf"(?<![\w]){re.escape(k)}(?![\w])", low) for k in _LATIN_KEYS if len(k) > 2):
        g.append("latin")
    if _DIALECT.search(label.lower()):
        g.append("dialect")
    return g
