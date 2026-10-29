"""Spoken Vietnamese for synthetic requests: numbers, money, times and days as people say them, and the openings,
particles and regional words of the train recordings (Northern, Central, Southern)."""
from __future__ import annotations

import random
from datetime import datetime, timedelta

DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
WEEKDAYS = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"]

# Regional styles: openings, closings ({me}: how the speaker calls themself, fixed for one request) and pronouns.
STYLES = {
    "north": {"open": ["", "", "", "Em ơi, ", "Trợ lý ơi, ", "Này, ", "Ờ, ", "Ừm, ", "Ơ này, "],
              "close": ["", " nhé", " nhé", " nha", " giúp {me} nhé", " hộ {me} nhé", " với", " giúp {me} với", " cho {me} nhé"],
              "please": ["giúp {me}", "hộ {me}", "cho {me}", ""], "me": ["tôi", "mình", "anh", "chị", "em"]},
    "central": {"open": ["", "", "Con ơi, ", "Em ơi, ", "Rứa thì ", "Ờ, "],
                "close": ["", " nghe", " hỉ", " nghe em", " giùm {me} nghe", " cho {me} nghe", " với nghe"],
                "please": ["giùm", "giùm {me}", "cho {me}", ""], "me": ["tui", "anh", "cô", "chị"]},
    "south": {"open": ["", "", "Ê em, ", "Em ơi, ", "Bé ơi, ", "Ờ, ", "Nè, "],
              "close": ["", " nha", " nghen", " giùm {me} nha", " dùm {me} nha", " nha em", " đi nha"],
              "please": ["giùm", "dùm", "giùm {me}", "dùm {me}", ""], "me": ["tui", "anh", "chị", "tôi"]},
}
# Questions end with a question particle, not with a request ("... bao nhiêu với" sounds wrong).
QUESTION_CLOSE = {"north": ["", "", "", " vậy", " nhỉ", " thế"], "central": ["", "", " rứa", " hè", " vậy"],
                  "south": ["", "", " vậy", " ta", " ha", " vậy ta"]}
IMPERATIVES = ("đặt", "đăng", "bật", "tắt", "mở", "xem", "kiểm", "tra ", "nạp", "ghi", "thêm", "huỷ", "hủy", "xoá", "xóa", "tìm", "nhắn",
               "gửi", "chỉnh", "để ", "giảm", "tăng", "chuyển", "gọi", "hẹn", "đếm", "bấm", "báo", "nhắc", "mua", "gia hạn", "theo dõi", "phát",
               "lưu", "liệt kê", "tổng kết", "so sánh", "dịch", "cho ", "giữ", "thuê", "đổi", "đánh dấu", "nộp", "tạo", "chặn", "khoá", "khóa",
               "giới hạn", "đưa", "lấy", "gom", "nhờ", "giúp", "đọc", "mời", "dọn", "rửa", "xin", "trả")
QUESTION_END = ("không", "chưa", "bao nhiêu", "mấy", "nào", "gì", "đâu", "vậy", "bao lâu", "thế nào", "ra sao", "mấy giờ")
QUESTION_WORDS = ("bao nhiêu", "bao lâu", "bao giờ", "khi nào", "thế nào", "ra sao", "ở đâu", "thứ mấy", "ngày mấy", "mấy giờ", " mấy ",
                  " nào ", " gì ", " ai ", "tại sao", "vì sao")
COMMAND_END = (" đi", " luôn", " giúp", " hộ", " giùm", " dùm", " nhé", " nha")


def is_question(core: str) -> bool:
    """Whether a request is said as a question, judged on its last clause ("làm hộ chiếu cần bao lâu, lệ phí bao nhiêu" is one,
    "kiểm tra xem còn bao nhiêu data" is not)."""
    clause = " " + " ".join(core.lower().strip().rstrip(".!?").split(",")[-1].split()) + " "
    if clause.strip().startswith(IMPERATIVES) or clause.rstrip().endswith(COMMAND_END):
        return False
    return clause.rstrip().endswith(QUESTION_END) or any(w in clause for w in QUESTION_WORDS)


WITHDRAW = [". À thôi khỏi, không cần đâu.", "... à thôi, để sau đi.", ", à mà thôi khỏi nha.", ". Ờ mà thôi, chưa cần đâu.",
            ". À khoan, thôi khỏi làm nha.", ". Mà thôi, để tự làm."]


def number_words(n: int) -> str:
    """Vietnamese reading of 0 <= n < 1000."""
    if n < 10:
        return DIGITS[n]
    if n < 20:
        return "mười" + ("" if n == 10 else " " + ("lăm" if n % 10 == 5 else DIGITS[n % 10]))
    if n < 100:
        tens, unit = divmod(n, 10)
        word = DIGITS[tens] + " mươi"
        if unit:
            word += " " + {1: "mốt", 4: "tư", 5: "lăm"}.get(unit, DIGITS[unit])
        return word
    hundreds, rest = divmod(n, 100)
    word = DIGITS[hundreds] + " trăm"
    if rest:
        word += (" lẻ " + DIGITS[rest]) if rest < 10 else " " + number_words(rest)
    return word


def say_int(n: int, rng: random.Random, words: float = 0.5) -> str:
    return number_words(n) if n < 1000 and rng.random() < words else str(n)


def say_money(amount: int, rng: random.Random) -> str:
    """Spoken amount of đồng: 150000 -> "150 nghìn" / "một trăm năm mươi nghìn" / "150k"; 2500000 -> "2 triệu rưỡi"."""
    if amount >= 1_000_000 and amount % 100_000 == 0:
        m, rest = divmod(amount, 1_000_000)
        head = say_int(m, rng)
        if rest == 0:
            return f"{head} triệu"
        if rest == 500_000 and rng.random() < 0.5:
            return f"{head} triệu rưỡi"
        return f"{head} triệu {say_int(rest // 1000, rng)} nghìn" if rng.random() < 0.6 else f"{head} triệu {rest // 100_000}"
    if amount % 1000 == 0:
        k = amount // 1000
        unit = rng.choice(["nghìn", "nghìn", "ngàn", "k"])
        return f"{k}k" if unit == "k" else f"{say_int(k, rng)} {unit}"
    return f"{amount:,}".replace(",", ".") + " đồng"


def say_time(hour: int, minute: int, rng: random.Random) -> str:
    """9:30 -> "9 rưỡi sáng" / "chín giờ ba mươi sáng"; 15:00 -> "3 giờ chiều"."""
    period = "sáng" if hour < 11 else "trưa" if hour < 13 else "chiều" if hour < 18 else "tối"
    h12 = hour if hour <= 12 else hour - 12
    h = say_int(h12, rng, 0.5)
    if minute == 0:
        core = f"{h} giờ"
    elif minute == 30 and rng.random() < 0.6:
        core = f"{h} rưỡi" if rng.random() < 0.5 else f"{h} giờ rưỡi"
    else:
        core = f"{h} giờ {say_int(minute, rng, 0.5)}" + (" phút" if rng.random() < 0.3 else "")
    return f"{core} {period}"


def say_day(now: datetime, day: datetime, rng: random.Random) -> str:
    delta = (day.date() - now.date()).days
    if delta == 0:
        return rng.choice(["hôm nay", "nay", "bữa nay"])
    if delta == 1:
        return rng.choice(["mai", "ngày mai"])
    if delta == 2:
        return rng.choice(["ngày kia", "mốt"])
    if delta == -1:
        return rng.choice(["hôm qua", "qua"])
    if 2 < delta < 7:
        return WEEKDAYS[day.weekday()] + rng.choice([" này", " tuần này", ""])
    if 7 <= delta < 14:
        return WEEKDAYS[day.weekday()] + " tuần sau"
    return f"ngày {day.day} tháng {day.month}"


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + dt.strftime("%z")[:3] + ":" + dt.strftime("%z")[3:]


def future_day(now: datetime, rng: random.Random, max_days: int = 9) -> datetime:
    return now + timedelta(days=rng.choice([1, 1, 1, 2, 3, 4, 5, 6, max_days]))


class Voice:
    """One speaker: a regional style and a pronoun used for the whole request. Version 1 is the round-1 wording (no
    question closings, the first letter after an opening lowered), kept so the round-1 new-app set can be rebuilt as it was."""

    def __init__(self, rng: random.Random, version: int = 2):
        self.rng = rng
        self.version = version
        self.region = rng.choice(["north", "north", "central", "south", "south"])
        self.style = STYLES[self.region]
        self.me_word = rng.choice(self.style["me"])

    def wrap(self, core: str) -> str:
        openings, closings = self.style["open"], self.style["close"]
        if self.me_word == "em":  # a speaker who calls themself "em" does not call the assistant "em" (or "con", "bé")
            openings = [o for o in openings if not o.startswith(("Em ", "Con ", "Bé "))]
            closings = [c for c in closings if not c.endswith(" em")]
        if self.me_word != "cô":  # "con ơi" is how an older speaker (cô) talks to the assistant
            openings = [o for o in openings if not o.startswith("Con ")]
        if any(w in f" {core} " for w in (" giúp ", " hộ ", " giùm ", " dùm ", f" cho {self.me_word} ")):
            closings = [c for c in closings if "{me}" not in c and not any(w in c for w in ("giúp", "hộ", "giùm", "dùm"))]
        question = self.version >= 2 and is_question(core)
        if question:
            closings = QUESTION_CLOSE[self.region]
        opening = self.rng.choice(openings)
        closing = self.rng.choice(closings).format(me=self.me_word)
        if self.version == 1:
            core = core.strip().rstrip(".!")
            if opening and not core[:2].isupper():
                core = core[:1].lower() + core[1:]
        else:  # templates write cores in lower case, so a capital letter here starts a name: keep it
            core = core.strip().rstrip(".!?")
        text = opening + core + closing
        text = text[:1].upper() + text[1:]
        if question:
            return text + self.rng.choice(["?", "?", "?", ""])
        return text if text.endswith((".", "?", "!")) else text + self.rng.choice([".", ".", "!", ""])

    def please(self) -> str:
        return self.rng.choice(self.style["please"]).format(me=self.me_word)

    def me(self) -> str:
        return self.me_word

    def pick(self, *options):
        return self.rng.choice(options)
