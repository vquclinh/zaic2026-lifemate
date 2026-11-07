"""Brings TTS request labels to the writing of the train references (ASR round 15), so the recogniser is not taught a
style the references never use. The ASR is trained to write exactly the label, and its transcripts are what the agent
reads, so a label style unlike the references would show up as word errors and as text the agent never saw.

What the train references do (measured on the train_fit turns; scripts/make_tts_text.py prints both sides):
  - numbers: written as words most of the time, with a share of digits that depends on the unit ("chín giờ" 84%,
    "2 triệu" about half, "24 độ" about half, phone numbers spelled out digit by digit); never "9:30", "9h", "60k",
    "15%", "15/11" or "4.500.000"
  - openings ("Ờ, ", "Em ơi, ", "Nè, "...) and closing particles ("nha", "nghe", "nghen", "hỉ"...) less often than our
    request templates use them
  - no "!" at the end

`Profile.of(texts)` counts these on a set of texts; `plan(real, tts)` gives the share of each feature to keep in the TTS
labels so that their rates match the references; `restyle(label, region, rng, plan)` applies it. A label is changed
only by removing an opening or a closing particle, or by writing a number in words or in the reference's digit form;
the voice then reads the new label (speakable), so speech and label stay the same words.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from lifemate.synth.scenarios.vi import is_question
from lifemate.synth.tts_text import read_digits, read_int

_NUM_WORDS = ("không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mươi|mốt|tư|lăm|nhăm|trăm|linh|lẻ|rưỡi|nửa|hăm|băm|"
              "chục|nghìn|ngàn|triệu")
UNITS = ("giờ", "phút", "tiếng", "ngày", "tháng", "năm", "nghìn", "ngàn", "triệu", "tỷ", "trăm", "đồng", "độ",
         "phần trăm", "người", "chỗ", "số", "lần", "cái", "km", "kg", "tuổi", "tầng", "phòng", "bước", "viên", "ly",
         "suất", "vé", "tập", "trang", "điểm", "giây", "chai", "hộp", "cuốn", "đêm", "bàn", "món")
PREFIXES = ("ngày", "tháng", "số", "tầng", "phòng", "tập", "lớp", "quận", "chuyến", "nhà")  # "tháng 6", "số 16"
_UNIT_RE = "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True))
# a number token not glued to letters or other digits (codes such as VTV3, SE12, A27-18 are left alone)
_SPAN = re.compile(r"(?<![\w.,:/-])(\d+(?:[.,:/]\d+)*)(h\d{0,2}|k|%)?(?![\w-])(?:\s(" + _UNIT_RE + r")(?!\w))?",
                   re.IGNORECASE)
_WORD_UNIT = re.compile(r"(?<!\w)(?:" + _NUM_WORDS + r")\s(" + _UNIT_RE + r")(?!\w)", re.IGNORECASE)
_WORD_PREFIX = re.compile(r"(?<!\w)(" + "|".join(PREFIXES) + r")\s(?:" + _NUM_WORDS + r")(?!\w)", re.IGNORECASE)
_SPELLED = re.compile(r"(?<!\w)(?:(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)\s){6,}", re.IGNORECASE)

_FILLER = r"(?:ờ thì|ờ à|à ừm|à ờ|ừm|ờ|ơ|à|ừ)"
_CALL = r"(?:em ơi|con ơi|bé ơi|trợ lý ơi|ê em|ơ này|này|nè|ê|rứa thì)"
OPENING = re.compile(rf"^(?:{_FILLER}(?:,|\.\.\.|…)?\s+)?(?:{_CALL}(?:,|\.\.\.|…)?\s+)?", re.IGNORECASE)
PARTICLES = ("nha em", "nghe em", "với nghe", "đi nha", "nha", "nhé", "nghen", "nghe", "hỉ", "hè", "ha", "ta", "với")
_TUI = re.compile(r"(?<!\w)tui(?!\w)", re.IGNORECASE)
_CLOSING = re.compile(r"\s(" + "|".join(PARTICLES) + r")(?=[.?!…]*$)", re.IGNORECASE)


def _before(m: re.Match) -> str:
    words = m.string[:m.start()].split()
    return words[-1].lower() if words else ""


def _kind(num: str, suffix: str | None, unit: str | None, before: str = "") -> tuple[str, str]:
    """(form, unit key) of a number token: form says how it is written, the key how the references are counted."""
    s = (suffix or "").lower()
    u = (unit or "").lower()
    if s.startswith("h") or ":" in num:
        return "clock", "giờ"
    if "/" in num:
        return "date", "tháng"
    if s == "%":
        return "percent", "phần trăm"
    if s == "k":
        return "k", "nghìn"
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num):
        return "grouped", "triệu" if len(num.replace(".", "")) > 6 else "nghìn"
    if re.fullmatch(r"\d{6,}", num) or (num.startswith("0") and len(num) > 1 and num.isdigit()):
        return "long", "long"
    if u:
        return "unit", u
    if before in PREFIXES:
        return "bare", f"{before} _"
    return "bare", "bare"


@dataclass
class Profile:
    """Counts on a set of texts: digit / word numbers per unit, openings, closing particles."""
    n: int = 0
    digits: Counter = field(default_factory=Counter)
    words: Counter = field(default_factory=Counter)
    openings: int = 0
    closings: Counter = field(default_factory=Counter)
    bangs: int = 0
    tui: int = 0
    questions: int = 0
    marked: int = 0

    @classmethod
    def of(cls, texts) -> Profile:
        p = cls()
        for t in texts:
            p.n += 1
            for m in _SPAN.finditer(t):
                p.digits[_kind(m.group(1), m.group(2), m.group(3), _before(m))[1]] += 1
            for m in _WORD_UNIT.finditer(t):
                p.words[m.group(1).lower()] += 1
            for m in _WORD_PREFIX.finditer(t):
                p.words[f"{m.group(1).lower()} _"] += 1
            p.tui += len(_TUI.findall(t))
            q = is_question(t)
            p.questions += q
            p.marked += q and t.rstrip().endswith("?")
            p.words["long"] += len(_SPELLED.findall(t))
            p.openings += bool(OPENING.match(t).group(0))
            m = _CLOSING.search(t)
            if m:
                p.closings[m.group(1).lower()] += 1
            p.bangs += t.rstrip().endswith("!")
        return p

    def digit_share(self, key: str, pooled: float) -> float:
        d, w = self.digits[key], self.words[key]
        return d / (d + w) if d + w >= 10 else pooled

    def pooled(self) -> float:
        keys = [k for k in self.digits.keys() | self.words.keys() if k != "bare"]
        d, w = sum(self.digits[k] for k in keys), sum(self.words[k] for k in keys)
        return d / max(1, d + w)


def plan(real: Profile, tts: Profile) -> dict:
    """Share of each feature to keep in the TTS labels (after the fixed rewrites) so their rates match the references."""
    pooled = real.pooled()
    keys = tts.digits.keys()
    keep_digits = {}
    for k in keys:
        r, t = real.digit_share(k, pooled), tts.digit_share(k, pooled)
        keep_digits[k] = 1.0 if t <= 0 else min(1.0, r / t)
    # a number with neither unit nor prefix ("xe buýt 16", "huyết áp 112"): its spoken-word form cannot be told from
    # other words, so the share of digits cannot be counted; such numbers keep digits at the pooled share
    keep_digits["bare"] = pooled
    rate = lambda c, p: c / max(1, p.n)
    keep_open = min(1.0, rate(real.openings, real) / max(1e-9, rate(tts.openings, tts)))
    keep_close = {k: min(1.0, rate(real.closings[k], real) / max(1e-9, rate(v, tts))) for k, v in tts.closings.items()}
    keep_tui = min(1.0, rate(real.tui, real) / max(1e-9, rate(tts.tui, tts)))
    r_q, t_q = real.marked / max(1, real.questions), tts.marked / max(1, tts.questions)
    add_q = max(0.0, (r_q - t_q) / max(1e-9, 1 - t_q))
    return {"pooled": pooled, "keep_digits": keep_digits, "keep_open": keep_open, "keep_close": keep_close,
            "keep_tui": keep_tui, "add_question_mark": add_q}


def _clock(num: str) -> tuple[int, int]:
    parts = re.split(r"[:hH]", num, maxsplit=1)
    return int(parts[0]), int(parts[1]) if len(parts) > 1 and parts[1] else 0


def _digit_form(num: str, form: str) -> str:
    """The form the references use when they do write digits: "9 giờ 30", "15 tháng 11" (and "60 nghìn", "15 phần
    trăm" through the caller's tail)."""
    if form == "clock":
        h, mi = _clock(num)
        return f"{h} giờ" + (f" {mi}" if mi else "")
    if form == "date":
        d, mo = num.split("/")[:2]
        return f"{int(d)} tháng {int(mo)}"
    return num


def _words(num: str, form: str, region: str, rng: random.Random) -> str:
    if form == "clock":
        h, mi = _clock(num)
        if mi == 30 and rng.random() < 0.3:
            return f"{read_int(h, region, rng)} giờ rưỡi"
        return f"{read_int(h, region, rng)} giờ" + (f" {read_int(mi, region, rng)}" if mi else "")
    if form == "date":
        d, mo = num.split("/")[:2]
        return f"{read_int(int(d), region, rng)} tháng {read_int(int(mo), region, rng)}"
    if form == "long":
        return read_digits(num)
    if re.fullmatch(r"\d+[.,]\d+", num) and form != "grouped":
        whole, frac = re.split(r"[.,]", num)
        frac_said = read_digits(frac) if frac.startswith("0") else read_int(int(frac), region, rng)
        return f"{read_int(int(whole), region, rng)} phẩy {frac_said}"
    return read_int(int(num.replace(".", "")), region, rng)


def restyle(label: str, region: str, rng: random.Random, p: dict) -> str:
    """The label written the way the references write (see the module docstring)."""
    t = label.strip()
    m = OPENING.match(t)
    if m.group(0) and rng.random() >= p["keep_open"]:
        rest = t[m.end():]
        if rest:
            t = rest[:1].upper() + rest[1:]
    m = _CLOSING.search(t)
    if m and rng.random() >= p["keep_close"].get(m.group(1).lower(), 1.0):
        t = t[:m.start()] + t[m.end():]
    t = re.sub(r"!+(?=\s*$)", ".", t)
    t = _TUI.sub(lambda m: m.group(0) if rng.random() < p.get("keep_tui", 1.0) else
                 ("Tôi" if m.group(0)[0].isupper() else "tôi"), t)
    if not t.endswith("?") and is_question(t) and rng.random() < p.get("add_question_mark", 0.0):
        t = t.rstrip(".…! ") + "?"

    def num_sub(m: re.Match) -> str:
        num, suffix, unit = m.group(1), m.group(2), m.group(3)
        form, key = _kind(num, suffix, unit, _before(m))
        if form == "clock":
            num = num + (suffix or "")
            h, mi = _clock(num)
            if h > 24 or mi > 59:
                return m.group(0)
        lead = ""
        if form == "date":
            d, mo = (int(x) for x in num.split("/")[:2])
            if not (1 <= d <= 31 and 1 <= mo <= 12):
                return m.group(0)
            if not m.string[:m.start()].lower().endswith("ngày "):
                lead = "ngày "
        tail = {"k": " nghìn", "percent": " phần trăm"}.get(form, "") + (f" {unit}" if unit else "")
        if form == "grouped" or rng.random() >= p["keep_digits"].get(key, p["pooled"]):
            if form == "clock" and unit and unit.lower() == "giờ":
                tail = ""
            return lead + _words(num, form, region, rng) + tail
        return lead + _digit_form(num, form) + tail

    t = _SPAN.sub(num_sub, t)
    return re.sub(r"\s+", " ", t).strip()
