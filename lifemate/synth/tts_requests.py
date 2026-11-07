"""Requests for synthetic speech (ASR round 15), dense in what the recogniser gets wrong: amounts, phone and account
numbers, times, dates, durations, codes and plates, people's names, places, and brands or English words.

Written like the train references (mixed digits and words, via scenarios/vi.py) and wrapped by a regional Voice
(openings, closings, pronouns; Huế / Quảng words for central voices via tts_text.central). Only the text matters
here: no state, no labels for the agent. Every name, place and sentence is invented or generic.

    rng = random.Random(7); label, region = dense_request(rng)
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

from .scenarios.vi import STYLES, WEEKDAYS, Voice, say_day, say_int, say_money, say_time
from .tts_text import central

SURNAMES = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương", "Lý", "Trương", "Đinh", "Lâm", "Mai", "Tô", "Châu", "Lưu", "Tạ", "Cao", "Hà", "Thái", "Kiều", "Quách", "Lương", "Tôn", "Văn", "Ung", "Khúc"]
MIDDLE = ["Văn", "Thị", "Hữu", "Minh", "Thanh", "Ngọc", "Quốc", "Đức", "Thu", "Bảo", "Gia", "Hoài", "Kim", "Xuân", "Phương", "Công", "Tuấn", "Anh", "Diệu", "Khánh", "Như"]
GIVEN = ["Lan", "Hùng", "Hương", "Tuấn", "Hà", "Linh", "Nam", "Mai", "Đoan", "Thục", "Khoa", "Phúc", "Nhi", "Vy", "Trâm", "Quyên", "Thảo", "Hạnh", "Sơn", "Dũng", "Hải", "Long", "Phong", "Hiếu", "Tâm", "Trinh", "Nguyệt", "Duy", "Khánh", "Toàn", "Thắng", "Vinh", "Yến", "Nhung", "Loan", "Huệ", "Cường", "Lộc", "Tài", "Bích", "Diễm", "Oanh", "Quỳnh", "Uyên", "Ánh", "Giang", "Kiên", "Luân", "My", "Nhàn", "Thơ", "Tú", "Quân", "Đạt", "Bình", "An", "Hậu", "Lực", "Trọng", "Tín", "Xuyến", "Thoa", "Sương", "Hiền"]
KIN = ["anh", "chị", "em", "cô", "chú", "bác", "dì", "cậu", "mợ", "ông", "bà", "bé"]
STREETS = ["Nguyễn Trãi", "Lê Lợi", "Trần Hưng Đạo", "Hai Bà Trưng", "Lý Thường Kiệt", "Điện Biên Phủ", "Võ Văn Tần", "Nguyễn Huệ", "Bạch Đằng", "Hùng Vương", "Phan Chu Trinh", "Lê Duẩn", "Ngô Quyền", "Trần Phú", "Nguyễn Văn Linh", "Hoàng Diệu", "Đống Đa", "Kim Mã", "Cầu Giấy", "Phạm Văn Đồng", "Lạc Long Quân", "Hàm Nghi", "Chi Lăng", "Phú Mỹ Hưng"]
CITIES = ["Hà Nội", "Hải Phòng", "Hạ Long", "Vinh", "Đồng Hới", "Đông Hà", "Huế", "Đà Nẵng", "Hội An", "Tam Kỳ", "Quảng Ngãi", "Quy Nhơn", "Tuy Hòa", "Nha Trang", "Đà Lạt", "Buôn Ma Thuột", "Phan Thiết", "Vũng Tàu", "Sài Gòn", "Cần Thơ", "Phú Quốc", "Rạch Giá", "Cà Mau", "Thanh Hóa", "Sa Pa"]
CENTRAL_CITIES = ("Huế", "Đà Nẵng", "Hội An", "Tam Kỳ", "Quảng Ngãi", "Đồng Hới", "Đông Hà", "Quy Nhơn")
RIDES = ("Grab", "Be", "Xanh SM", "Gojek")
AIRLINES = ("Vietjet Air", "Vietnam Airlines", "Bamboo Airways")
BUSES = ("Phương Trang", "Futa Bus", "Hoàng Long", "Thành Bưởi", "Kumho")
SHOPS = ("Shopee", "Tiki", "Lazada", "Sendo")
CAFES = ("Highlands Coffee", "Starbucks", "Phúc Long", "The Coffee House", "Cộng Cà Phê", "Katinat")
STORES = ("Circle K", "GS25", "WinMart", "Lotte Mart", "Aeon Mall", "Bách Hóa Xanh", "Co.opmart", "Pharmacity", "Guardian")
FOOD = ("KFC", "Lotteria", "Jollibee", "Pizza Hut", "Domino's", "Phở Thìn", "Bún Chả Hương Liên", "Cơm Tấm Cali")
BANKS = ("Techcombank", "Vietcombank", "VPBank", "MB Bank", "ACB", "Agribank", "BIDV", "Sacombank")
WALLETS = ("Momo", "ZaloPay", "VNPay")
APPS = ("Zalo", "Messenger", "Facebook", "Gmail", "TikTok", "YouTube", "Spotify", "Netflix")
DEVICES = ("iPhone", "Samsung Galaxy", "MacBook", "AirPods", "iPad", "laptop", "smart TV", "camera", "robot hút bụi")
DRINKS = ("trà sữa trân châu", "cà phê sữa đá", "bạc xỉu", "latte", "matcha đá xay", "trà đào cam sả", "cappuccino")
ITEMS = ("gạo ST25", "sữa tươi", "bỉm", "nước mắm", "dầu gội", "khẩu trang", "pin AA", "giấy ăn", "trứng gà", "mì gói")
UNITS = ("hộp", "chai", "gói", "túi", "thùng", "cái", "lốc", "ký")
EVENTS = ("concert Mỹ Tâm", "liveshow Đen Vâu", "đêm nhạc Trịnh", "trận Việt Nam gặp Thái Lan", "festival Huế",
          "hội chợ ẩm thực", "show Anh Trai Say Hi")
LOANS = ("voucher", "meeting", "deadline", "file", "link", "app", "online", "wifi", "password", "mã OTP", "QR code",
         "shipper", "order", "combo", "tour", "check in", "booking", "video call", "group chat", "playlist", "podcast")


class R:
    """Slot helpers bound to one random generator and one 'now'."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.now = datetime(2026, rng.randint(1, 12), rng.randint(1, 28), rng.randint(7, 21), 0)  # noqa: DTZ001 - only day gaps are said

    def pick(self, *xs):
        return self.rng.choice(xs if len(xs) > 1 else xs[0])

    def person(self, full: float = 0.35) -> str:
        r = self.rng
        name = r.choice(GIVEN)
        if r.random() < full:
            name = f"{r.choice(SURNAMES)} {r.choice(MIDDLE)} {name}"
        elif r.random() < 0.3:
            name = f"{r.choice(MIDDLE)} {name}"
        return name if r.random() < 0.15 else f"{r.choice(KIN)} {name}"

    def phone(self) -> str:
        r = self.rng
        return r.choice(["09", "08", "03", "07", "05"]) + "".join(str(r.randint(0, 9)) for _ in range(8))

    def digits(self, n: int) -> str:
        return "".join(str(self.rng.randint(0, 9)) for _ in range(n))

    def money(self) -> str:
        r = self.rng
        amount = r.choice([r.randint(1, 99) * 1000, r.randint(10, 999) * 1000, r.randint(1, 50) * 100_000,
                           r.randint(1, 30) * 1_000_000, r.randint(1, 9) * 500_000])
        if r.random() < 0.25:  # written in full, as some references do
            return f"{amount:,}".replace(",", ".") + r.choice([" đồng", ""])
        return say_money(amount, r)

    def time(self) -> tuple[str, int, int]:
        r = self.rng
        h, m = r.randint(5, 22), r.choice([0, 0, 0, 15, 30, 30, 45, 10, 20, 40, 5, 50])
        return (say_time(h, m, r) if r.random() < 0.8 else f"{h}:{m:02d}" if r.random() < 0.5 else f"{h}h{m:02d}"), h, m

    def day(self) -> str:
        r = self.rng
        d = self.now + timedelta(days=r.choice([0, 1, 1, 2, 3, 5, 8, 12, 20]))
        if r.random() < 0.3:
            return f"ngày {d.day} tháng {d.month}" if r.random() < 0.6 else f"ngày {d.day}/{d.month}"
        return say_day(self.now, d, r)

    def n(self, lo: int, hi: int, words: float = 0.5) -> str:
        return say_int(self.rng.randint(lo, hi), self.rng, words)

    def duration(self) -> str:
        r = self.rng
        return r.choice([f"{self.n(10, 50)} phút", f"{self.n(1, 3)} tiếng", f"{self.n(1, 2)} tiếng rưỡi",
                         "nửa tiếng", f"{self.n(1, 5)} tiếng {self.n(10, 45)} phút"])

    def address(self) -> str:
        r = self.rng
        return r.choice([f"số {r.randint(1, 299)} {r.choice(STREETS)}",
                         f"hẻm {r.randint(1, 120)} số {r.randint(1, 40)} {r.choice(STREETS)}",
                         f"ngõ {r.randint(1, 200)} {r.choice(STREETS)}",
                         f"chung cư {r.choice('ABCDE')}{r.randint(1, 12)} phòng {r.randint(1, 30)}{r.randint(0, 9)}{r.randint(1, 9)}"])

    def plate(self) -> str:
        r = self.rng
        return f"{r.randint(11, 99)}{r.choice('ABCDEFGHKLM')}{r.choice(['', str(r.randint(1, 9))])}-{self.digits(3)}.{self.digits(2)}"

    def code(self, letters: int = 2, digits: int = 4) -> str:
        r = self.rng
        return "".join(r.choice("ABCDEFGHKLMNPQRSTVXY") for _ in range(letters)) + self.digits(digits)


def _templates(s: R, me: str) -> list[str]:
    """One request core per template (all drawn, one is used)."""
    r = s.rng
    t1, _, _ = s.time()
    t2, _, _ = s.time()
    c1, c2 = r.sample(CITIES, 2)
    k = s.n(1, 6, 0.6)
    return [
        f"chuyển {s.money()} cho {s.person()} số tài khoản {s.digits(r.choice([10, 12, 13]))} ngân hàng {s.pick(BANKS)}",
        f"gọi cho {s.person()} số {s.phone()}",
        f"lưu số {s.phone()} tên là {s.person(0.6)}",
        f"nhắn {s.person()} là {s.day()} {t1} gặp ở {s.pick(CAFES)} {s.pick(STREETS)}",
        f"đặt lịch họp với {s.person()} lúc {t1} {s.day()}, kéo dài {s.duration()}",
        f"nhắc {me} {s.day()} lúc {t1} đóng tiền điện {s.money()}",
        f"đặt báo thức {t1} {r.choice(WEEKDAYS)} và {r.choice(WEEKDAYS)}",
        f"đặt xe {s.pick(RIDES)} từ {s.address()} tới {s.pick(STORES + CAFES)} lúc {t1}",
        f"đặt {k} vé {s.pick(AIRLINES)} từ {c1} đi {c2} {s.day()}, chuyến {t1}",
        f"chuyến bay {r.choice(['VN', 'VJ', 'QH'])}{r.randint(100, 1999)} {s.day()} mấy giờ cất cánh",
        f"đặt {k} vé xe {s.pick(BUSES)} {c1} đi {c2} chuyến {t1} {s.day()}, ghế {r.choice('ABC')}{r.randint(1, 40)}",
        f"mua {k} vé {s.pick(EVENTS)} hạng {r.choice(['VIP', 'thường', 'GA'])} giá {s.money()} một vé",
        f"xe buýt số {r.randint(1, 160)} tới trạm {s.pick(STREETS)} lúc mấy giờ",
        f"order {k} ly {s.pick(DRINKS)} size {r.choice('SML')} ở {s.pick(CAFES)} giao tới {s.address()}",
        f"thêm {k} {s.pick(UNITS)} {s.pick(ITEMS)} vào giỏ hàng {s.pick(SHOPS)}, dùng voucher giảm {r.choice([5, 10, 15, 20, 30, 50])}%",
        f"bật điều hoà {r.randint(16, 30)} độ, hẹn tắt sau {s.n(1, 8)} tiếng",
        f"hẹn nồi cơm nấu xong lúc {t1}, chế độ gạo lứt",
        f"ghi chi tiêu {s.money()} ăn trưa ở {s.pick(FOOD)}, trả bằng {s.pick(WALLETS)}",
        f"đặt mục tiêu đi {r.choice([5000, 6000, 7000, 8000, 10000, 12000, 15000])} bước mỗi ngày",
        f"ghi cân nặng hôm nay {r.randint(40, 95)},{r.randint(1, 9)} ký, huyết áp {r.randint(95, 150)} trên {r.randint(60, 95)}",
        f"đặt bàn {s.n(2, 12)} người ở {s.pick(FOOD)} lúc {t1} {s.day()}",
        f"đặt phòng khách sạn ở {c1} từ ngày {r.randint(1, 14)} đến ngày {r.randint(15, 28)} tháng {r.randint(1, 12)}, {s.n(1, 3)} phòng",
        f"gửi email cho {s.person()} file báo cáo tháng {r.randint(1, 12)}, deadline {s.day()}",
        f"tạo video call với {s.person()} lúc {t1} rồi gửi link qua {s.pick(APPS[:2])}",
        f"theo dõi đơn hàng mã {s.code(r.choice([2, 3]), r.choice([6, 8, 9]))}",
        f"xe biển số {s.plate()} đã đóng phí gửi xe tháng {r.randint(1, 12)} chưa",
        (f"giá cổ phiếu {r.choice(['FPT', 'VNM', 'HPG', 'VCB', 'MWG', 'TCB', 'SSI'])} hôm nay bao nhiêu, đặt mua "
         f"{r.choice([100, 200, 500, 1000])} cổ giá {say_int(r.randint(20, 150), r)} nghìn"),
        f"mở playlist {r.choice(['nhạc Trịnh', 'lofi chill', 'nhạc xuân', 'acoustic'])} trên {s.pick(APPS[5:])}, âm lượng {r.randint(2, 9)}0%",
        f"nạp {s.money()} vào số {s.phone()}",
        f"đổi {r.randint(1, 20) * 100} điểm lấy voucher {s.pick(CAFES + FOOD)}",
        f"đặt lịch khám răng cho {s.person()} lúc {t1} {s.day()} ở phòng khám {s.address()}",
        f"đặt sân cầu lông từ {t1} đến {t2} {s.day()}, sân số {r.randint(1, 12)}",
        f"đăng ký lớp yoga {r.choice(WEEKDAYS)} lúc {t1}, phòng {r.randint(101, 512)}",
        f"học phí {s.money()} hạn nộp ngày {r.randint(1, 28)} tháng {r.randint(1, 12)} phải không",
        f"phí quản lý căn hộ {r.choice('ABCD')}{r.randint(1, 30)}-{r.randint(1, 20):02d} tháng này bao nhiêu",
        f"kiểm tra số dư tài khoản {s.pick(BANKS)} đuôi {s.digits(4)}",
        f"đặt {k} bánh pizza cỡ {r.choice(['nhỏ', 'vừa', 'lớn', 'L', 'M'])} ở {r.choice(['Pizza Hut', 'Domino'])} giao lúc {t1}",
        f"thuê xe máy {s.n(1, 7)} ngày từ {s.day()}, giá {s.money()} một ngày",
        f"tìm tàu SE{r.randint(1, 22)} từ {c1} ra {c2} {s.day()}",
        f"hôm nay ở {s.pick(CITIES)} bao nhiêu độ, chiều {t1} có mưa không",
        f"mở {r.choice(['Netflix', 'YouTube'])} xem tập {r.randint(1, 40)} phim {r.choice(['Nhà Bà Nữ', 'Mai', 'Lật Mặt 7', 'Squid Game'])}",
        f"chia hoá đơn {s.money()} cho {s.n(2, 9)} người, gửi qua {s.pick(WALLETS)}",
        f"đặt lịch cắt tóc ở salon {r.choice(GIVEN)} lúc {t1} {s.day()}",
        f"mua {s.pick(DEVICES)} trên {s.pick(SHOPS)} giá dưới {s.money()}, giao trước {s.day()}",
        f"bật wifi rồi gửi password cho {s.person()} qua {s.pick(APPS[:3])}",
        f"đặt {s.pick(LOANS)} lúc {t1} {s.day()} với {s.person()} và {s.person()}",
        f"lớp {r.randint(6, 12)}{r.choice('ABCDE')}{r.randint(1, 9)} họp phụ huynh lúc {t1} {s.day()}, phòng {r.randint(101, 409)}",
        f"đổi lịch hẹn với {s.person()} từ {t1} sang {t2} {s.day()}",
        f"nhắc uống thuốc {s.n(1, 3)} viên lúc {t1}, {s.n(2, 3)} lần mỗi ngày trong {s.n(5, 14)} ngày",
        f"chuyển {s.money()} qua {s.pick(WALLETS)} số {s.phone()}",
    ]


def dense_request(rng: random.Random, central_share: float = 0.3, disfluent: float = 0.12) -> tuple[str, str]:
    """(label, region): one invented request in the style of the train references."""
    voice = Voice(rng, disfluent=disfluent)
    region = rng.choices(["north", "central", "south"], [(1 - central_share) / 2, central_share, (1 - central_share) / 2])[0]
    voice.region, voice.style = region, STYLES[region]
    voice.me_word = rng.choice(voice.style["me"])
    s = R(rng)
    core = rng.choice(_templates(s, voice.me_word))
    if region == "central" and rng.random() < 0.5:  # central speakers name central places more often
        for c in CITIES:
            if c in core and c not in CENTRAL_CITIES:
                core = core.replace(c, rng.choice(CENTRAL_CITIES), 1)
    label = voice.wrap(core)
    if region == "central":
        label = central(label, rng)
    return label, region
