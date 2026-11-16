"""Round-3 contrastive templates (`--set hard`) for the train apps, aimed at the four error classes of the 161 dev and
unseen samples sft2 got wrong (round 3 analysis):

* ask or act: the same words lead to an action when the reads find one candidate (or the value is said) and to
  sys.ask_missing_info when they find several (or the value is missing);
* conditions on tool results, with both outcomes drawn (wallet enough or not, rain or not, door open or locked);
* choosing by a criterion over a result (cheapest / earliest flight, lights except rooms with the fan on, bills due);
* time arithmetic (reminder N minutes before an event, leave-by time from a route, delay_minutes, minutes studied,
  a due date the day before an event), plus requests with two parts that must both be done.

Each template sets the state of the app it is about before the first call (`own`): a copy of the carrier's own state
or of a pool state, changed so that the branch drawn is the one the request meets. The carrier's history must not use
that app, so nothing said earlier contradicts the new state. Labels follow the train conventions counted in train
(look-first reads, optional arguments left out, one parameter per ask). The four held-out apps are never used.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from . import Ctx, Skip, template
from ..augment import fold, history_apps
from .common import contact, make_ids, spoken_name
from .vi import say_day, say_int, say_money, say_time

HARD = "h3_"  # name prefix of these templates (make_scenarios.py --set hard)


# -- helpers ------------------------------------------------------------------------------------------------------
def own(ctx: Ctx, app: str) -> dict:
    """The state of `app` for this request, to change before the first call."""
    if app in history_apps(ctx.sample):
        raise Skip(f"the history uses {app}")
    ctx.require(app)
    st = ctx.state.get(app)
    if not isinstance(st, dict):
        raise Skip(f"no {app} state")
    if app not in ctx.new_apps:
        ctx.new_apps.append(app)
    return st


def ymd(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")


def hm(dt: datetime) -> str:
    return dt.strftime("%H:%M")


def clock(day: datetime, hour: int, minute: int = 0) -> datetime:
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def when(ctx: Ctx, dt: datetime) -> str:
    """'8 giờ tối nay', '6 rưỡi sáng mai', '9 giờ sáng thứ bảy này' (with --disfluent sometimes '7 giờ, à không, 8 giờ
    tối nay')."""
    day = say_day(ctx.now, dt, ctx.rng)
    if day in ("hôm nay", "nay", "bữa nay"):
        day = ctx.pick("nay", "hôm nay")
    said = say_time(dt.hour, dt.minute, ctx.rng)
    if ctx.voice.disfluent:
        d = dt + timedelta(minutes=ctx.voice.drng.choice([-60, -30, 30, 60]))
        if d.date() == dt.date():
            said = ctx.voice.repair(said, say_time(d.hour, d.minute, ctx.voice.drng))
    return f"{said} {day}"


def say_minutes(n: int, ctx: Ctx) -> str:
    """15 -> 'mười lăm phút', 30 -> 'nửa tiếng', 90 -> 'một tiếng rưỡi', 120 -> 'hai tiếng'."""
    if n == 30 and ctx.chance(0.6):
        said = "nửa tiếng"
    elif n == 90 and ctx.chance(0.6):
        said = ctx.pick("một tiếng rưỡi", "tiếng rưỡi")
    elif n % 60 == 0 and ctx.chance(0.8):
        said = f"{say_int(n // 60, ctx.rng, 0.8)} tiếng"
    else:
        said = f"{say_int(n, ctx.rng)} phút"
    if ctx.voice.disfluent:
        d = n + ctx.voice.drng.choice([-10, -5, 5, 10, 15])
        if d > 0:
            said = ctx.voice.repair(said, f"{say_int(d, ctx.voice.drng)} phút")
    return said


def money(ctx: Ctx, amount: int) -> str:
    """An amount to send (with --disfluent sometimes a wrong amount first, then the one meant)."""
    said = say_money(amount, ctx.rng)
    if ctx.voice.disfluent:
        d = amount + ctx.voice.drng.choice([-1, 1, 2]) * (100_000 if amount < 1_000_000 else 500_000)
        if d > 0:
            said = ctx.voice.repair(said, say_money(d, ctx.voice.drng))
    return said


def next_id(items: list[dict], fallback: str) -> str:
    """A new ID in the style of the existing ones ('c_07' -> 'c_08', 'c007' -> 'c008')."""
    import re
    best = None
    for x in items:
        m = re.match(r"^(.*?)(\d+)$", str(x.get("id") or ""))
        if m and (best is None or int(m.group(2)) > int(best.group(2))):
            best = m
    if best is None:
        return fallback
    return f"{best.group(1)}{int(best.group(2)) + 1:0{len(best.group(2))}d}"


def phone_number(ctx: Ctx) -> str:
    return "09" + "".join(str(ctx.rng.randint(0, 9)) for _ in range(8))


def unique_names(items: list[dict], key: str = "name") -> list[dict]:
    return [x for x in items if sum(fold(y.get(key)) == fold(x.get(key)) for y in items) == 1]


def message_to(ctx: Ctx, channel: str | None = None):
    """(spoken recipient, send(content)) by SMS or Zalo (like common.messenger, set up before the first call)."""
    if channel is None:
        channel = "sms" if ctx.installed("sms") or not ctx.installed("chat_ott") else "chat_ott"
    if channel == "sms":
        ctx.require("contacts", "sms")
        person, name = contact(ctx)

        def send(content: str) -> None:
            ctx.call("contacts.search", query=name)
            ctx.call("sms.send", contact_id=person["id"], content=content)
        return spoken_name(name), send
    ctx.require("chat_ott")
    chats = unique_names((ctx.get("chat_ott") or {}).get("chats") or [])
    if not chats:
        raise Skip("no chat")
    chat = ctx.rng.choice(chats)

    def send(content: str) -> None:
        ctx.call("chat_ott.list_chats")
        ctx.call("chat_ott.send_message", chat_id=chat["id"], content=content)
    name = spoken_name(chat.get("name") or "")
    return (f"nhóm {name}" if chat.get("type") == "group" else f"Zalo cho {name}" if ctx.chance(0.5) else name), send


# -- A. ask or act ------------------------------------------------------------------------------------------------
def _idle(a: dict) -> None:
    a["state"] = {"status": "idle", "cycle": None, "delay_minutes": 0}


@template("appliances", 1.2)
def h3_appliance_stop(ctx: Ctx):
    """'Tắt cái máy đang chạy': stop it when one runs, ask which when two run, only the read when none runs."""
    st = own(ctx, "appliances")
    items = [a for a in st.get("appliances") or [] if a.get("cycles") and a.get("id")]
    if len(items) < 3:
        raise Skip("too few appliances")
    for a in items:
        _idle(a)

    def run(a):
        a["state"] = {"status": "running", "cycle": ctx.rng.choice(a["cycles"]), "delay_minutes": 0}
    mode = ctx.rng.choices(["named", "one", "two", "none", "all"], [2, 3, 3, 1, 2])[0]
    if mode == "named":
        named = unique_names(items)
        if not named:
            raise Skip("no appliance with a unique name")
        a = ctx.rng.choice(named)
        run(a)
        if ctx.chance(0.5):
            run(ctx.rng.choice([x for x in items if x is not a]))
        ctx.say(ctx.pick(f"dừng {a['name']} lại", f"tắt {a['name']} đi", f"cho {a['name']} ngừng chạy",
                         f"{a['name']} đang chạy đó, tắt {ctx.voice.please()} cái"))
        ctx.call("appliances.list")
        ctx.call("appliances.stop", appliance_id=a["id"])
        return
    k = {"one": 1, "two": 2, "none": 0, "all": ctx.rng.choice([1, 2, 2, 3])}[mode]
    running = ctx.rng.sample(items, k)
    for a in running:
        run(a)
    if mode == "all":
        ctx.say(ctx.pick("máy nào đang chạy thì tắt hết đi", "tắt hết mấy cái máy đang chạy trong nhà",
                         "dừng hết các máy đang chạy", "kiểm tra máy nào đang chạy thì cho ngừng hết"))
        ctx.call("appliances.list")
        for a in running:
            ctx.call("appliances.stop", appliance_id=a["id"])
        return
    ctx.say(ctx.pick("tắt cái máy đang chạy đi", "cái máy nào đang chạy đó, dừng nó lại", "dừng giùm cái máy đang chạy",
                     "có cái máy đang chạy ồn quá, tắt nó đi"))
    ctx.call("appliances.list")
    if k == 1:
        ctx.call("appliances.stop", appliance_id=running[0]["id"])
    elif k == 2:
        ctx.ask("appliances.stop", "appliance_id")


NOTE_FAMILIES = [
    ("đi chợ", [("Đi chợ cuối tuần", "Thịt ba chỉ, trứng gà, rau cải"), ("Đi chợ Tết", "Bánh chưng, mứt gừng, hoa cúc")],
     ["mua thêm hai bó rau muống", "một chai nước mắm", "mua thêm chục trứng vịt"]),
    ("họp phụ huynh", [("Họp phụ huynh lớp Bống", "Hỏi cô về điểm toán"), ("Họp phụ huynh lớp Tít", "Xin lịch học thêm tiếng Anh")],
     ["nhớ nộp tiền quỹ lớp", "hỏi cô về chuyến dã ngoại", "xin số điện thoại cô chủ nhiệm"]),
    ("công thức", [("Công thức canh chua", "Cá lóc, me chua, dứa, cà chua"), ("Công thức cá kho", "Cá basa, nước màu, tiêu, ớt")],
     ["nêm một chút đường phèn", "nêm hạt nêm sau cùng", "cho vài lát ớt"]),
    ("ý tưởng", [("Ý tưởng du lịch Tết", "Đà Lạt 3 ngày 2 đêm"), ("Ý tưởng quà sinh nhật mẹ", "Khăn lụa, máy massage cổ")],
     ["phương án đi Phú Quốc", "hỏi ý kiến của Lan", "đặt trước một tháng cho rẻ"]),
    ("mật khẩu wifi", [("Mật khẩu wifi nhà ngoại", "Mạng NhaNgoai_5G"), ("Mật khẩu wifi văn phòng", "Mạng VP_Tang3, hỏi lễ tân")],
     ["mật khẩu mới là hoa hồng 2026", "đổi sang mạng tầng hai"]),
    ("việc cơ quan", [("Việc cơ quan tuần này", "Gửi báo cáo tháng cho chị Thu"), ("Việc cơ quan tháng sau", "Lên kế hoạch tất niên")],
     ["gọi lại cho khách hàng bên Minh Phát", "cập nhật slide dự án", "duyệt bảng chấm công"]),
    ("sách", [("Sách muốn đọc", "Nhà giả kim, Đắc nhân tâm"), ("Sách mua cho con", "Doraemon, Thần đồng đất Việt")],
     ["cuốn Mắt biếc", "cuốn Dế Mèn phiêu lưu ký"]),
    ("thuốc", [("Thuốc của bố", "Huyết áp sáng 1 viên"), ("Thuốc của mẹ", "Canxi sau bữa trưa")],
     ["mua thêm một hộp vitamin C", "tái khám ngày 20", "uống thêm men tiêu hoá sau bữa tối"]),
]


@template("notes", 1.0)
def h3_note_append(ctx: Ctx):
    """'Ghi thêm vào ghi chú X': append when one note matches X, ask which when two do."""
    st = own(ctx, "notes")
    families = ctx.rng.sample(NOTE_FAMILIES, ctx.rng.randint(3, 5))
    target = families[0]
    mode = ctx.rng.choices(["ambiguous", "full", "keyword"], [4, 3, 3])[0]
    notes = []
    for fam in families:
        both = fam is target and mode in ("ambiguous", "full")
        notes += list(fam[1]) if both else [ctx.rng.choice(fam[1])]
    ctx.rng.shuffle(notes)
    ids = make_ids(ctx, ["note"], len(notes))
    st["notes"] = [{"id": i, "title": t, "content": c} for i, (t, c) in zip(ids, notes)]
    kw, _, additions = target
    mine = [n for n in st["notes"] if fold(kw) in fold(n["title"])]
    if mode == "full":
        note = ctx.rng.choice(mine)
        spoken = note["title"][:1].lower() + note["title"][1:]
    else:
        note = mine[0]
        spoken = kw
    if len([n for n in st["notes"] if fold(spoken) in fold(n["title"])]) != (2 if mode == "ambiguous" else 1):
        raise Skip("note titles overlap")
    add = ctx.rng.choice(additions)
    ctx.say(ctx.pick(f"ghi thêm vào ghi chú {spoken} là {add}", f"mở ghi chú {spoken}, ghi thêm {add}",
                     f"thêm vô ghi chú {spoken} dòng {add}", f"cái ghi chú {spoken} á, ghi thêm {add}"))
    ctx.call("notes.list")
    if mode == "ambiguous":
        ctx.ask("notes.append", "note_id")
    else:
        ctx.call("notes.append", note_id=note["id"], content=add)


REMINDER_TEXTS = ["uống thuốc", "gọi điện cho mẹ", "đóng tiền học cho con", "đi chợ", "tưới cây", "lấy đồ giặt",
                  "nộp báo cáo", "đón con", "tập thể dục", "rút tiền"]


@template("reminders", 1.0)
def h3_reminder_pick(ctx: Ctx):
    """Complete or delete a reminder: act when its text is unique or the time is said, ask when two share the text."""
    st = own(ctx, "reminders")
    texts = ctx.rng.sample(REMINDER_TEXTS, ctx.rng.randint(3, 5))
    target = texts[0]
    mode = ctx.rng.choices(["unique", "dup_time", "dup"], [4, 3, 3])[0]
    today = ctx.now
    hours = ctx.rng.sample([7, 8, 9, 11, 14, 16, 17, 19, 20, 21], len(texts) + 1)
    items = []
    for t, h in zip(texts, hours):
        day = today + timedelta(days=ctx.rng.choice([0, 0, 1]))
        items.append((t, clock(day, h, ctx.rng.choice([0, 0, 30, 15]))))
    if mode != "unique":
        day = items[0][1]
        other = clock(day, hours[-1], ctx.rng.choice([0, 30]))
        if abs(other.hour - day.hour) < 3:
            raise Skip("times too close")
        items.append((target, other))
    ctx.rng.shuffle(items)
    ids = make_ids(ctx, ["rem"], len(items))
    st["reminders"] = [{"id": i, "content": t, "time": ctx.iso(dt), "repeat": "once", "done": False}
                       for i, (t, dt) in zip(ids, items)]
    mine = [r for r in st["reminders"] if r["content"] == target]
    pick = ctx.rng.choice(mine)
    action = ctx.pick("complete", "complete", "delete")
    at_time = ""
    if mode == "dup_time" or (mode == "unique" and ctx.chance(0.3)):
        dt = datetime.fromisoformat(pick["time"])
        at_time = f" lúc {say_time(dt.hour, dt.minute, ctx.rng)}"
    if action == "complete":
        ctx.say(ctx.pick(f"cái nhắc {target}{at_time} {ctx.voice.me()} làm rồi, đánh dấu xong {ctx.voice.please()}",
                         f"đánh dấu xong cái nhắc {target}{at_time}", f"việc {target}{at_time} xong rồi, đánh dấu cái nhắc đó luôn"))
    else:
        ctx.say(ctx.pick(f"xoá cái nhắc {target}{at_time} đi", f"bỏ cái nhắc {target}{at_time} giùm",
                         f"huỷ cái nhắc {target}{at_time}, không cần nữa"))
    ctx.call("reminders.list")
    tool = "reminders.complete" if action == "complete" else "reminders.delete"
    if mode == "dup":
        ctx.ask(tool, "reminder_id")
    else:
        ctx.call(tool, reminder_id=pick["id"])


RELATIONS = {"đồng nghiệp": ["đồng nghiệp", "ở công ty", "bên công ty"], "hàng xóm": ["hàng xóm", "nhà bên cạnh"],
             "bạn đại học": ["bạn đại học", "bạn hồi đại học"], "bạn tập gym": ["bạn tập gym", "ở phòng gym"],
             "khách hàng": ["khách hàng", "bên khách hàng"], "em họ": ["em họ"], "thợ sửa điện": ["thợ điện", "thợ sửa điện"]}
SMS_TEXTS = ["tối nay về muộn chút", "mai bảy giờ qua đón", "tới nơi rồi", "nhớ mang hộ cái sạc",
             "họp dời sang ba giờ chiều", "chiều nay ghé lấy đồ", "rảnh thì gọi lại"]
KIN = {"mẹ", "bố", "ba", "má", "vợ", "chồng", "anh", "chị", "em", "con", "ông", "bà", "cô", "chú", "bác", "dì", "sếp", "cậu", "mợ", "thầy"}


@template("contacts", 1.4)
def h3_contact_reach(ctx: Ctx):
    """Call or text a name: act when the search finds one person (or the relation picks one), ask when two share it."""
    st = own(ctx, "contacts")
    channel = ctx.pick("call", "sms")
    ctx.require("phone" if channel == "call" else "sms")
    book = st.get("contacts") or []
    mode = ctx.rng.choices(["unique", "ambiguous", "relation"], [4, 3, 3])[0]
    if mode == "unique":
        person, query = contact(ctx, unique=True)
        spoken = spoken_name(query)
    else:
        plain = [c for c in book if c.get("name") and c["name"].split()[0].lower() not in KIN and len(c["name"].split()) <= 2
                 and sum(fold(c["name"]) in fold(x.get("name")) for x in book) == 1]
        if not plain:
            raise Skip("no plain name")
        first = ctx.rng.choice(plain)
        rel = ctx.rng.choice([r for r in RELATIONS if fold(r) not in fold(first.get("relation"))])
        twin = {"id": next_id(book, "c_99"), "name": first["name"], "relation": rel, "phone": phone_number(ctx)}
        if any(c["id"] == twin["id"] for c in book):
            raise Skip("id taken")
        book.insert(ctx.rng.randint(0, len(book)), twin)
        query = first["name"]
        person = twin
        spoken = first["name"]
        if mode == "relation":
            spoken = f"{first['name']} {ctx.rng.choice(RELATIONS[rel])}"
    if channel == "call":
        ctx.say(ctx.pick(f"gọi cho {spoken}", f"gọi điện cho {spoken} {ctx.voice.please()}", f"bấm máy gọi {spoken} đi",
                         f"gọi {spoken} giùm"))
    else:
        text = ctx.rng.choice(SMS_TEXTS)
        ctx.say(ctx.pick(f"nhắn tin cho {spoken} là {text}", f"gửi tin nhắn cho {spoken}, nói là {text}",
                         f"nhắn {spoken} là {text}"))
    ctx.call("contacts.search", query=query)
    tool = "phone.call" if channel == "call" else "sms.send"
    if mode == "ambiguous":
        ctx.ask(tool, "contact_id")
    elif channel == "call":
        ctx.call("phone.call", contact_id=person["id"])
    else:
        ctx.call("sms.send", contact_id=person["id"], content=text)


@template("alarm", 1.2, kind="ask")
def h3_missing_value(ctx: Ctx):
    """The same request with the value said (act) or left out (ask for that one parameter)."""
    given = ctx.chance(0.5)
    case = ctx.pick("alarm", "reminder", "transfer", "energy")
    me = ctx.voice.me()
    if case == "alarm":
        ctx.require("alarm")
        day = ctx.now + timedelta(days=1)
        if given:
            t = clock(day, ctx.rng.choice([5, 5, 6, 6, 6, 7]), ctx.rng.choice([0, 15, 30, 45]))
            ctx.say(ctx.pick(f"đặt báo thức {when(ctx, t)}", f"mai gọi {me} dậy lúc {say_time(t.hour, t.minute, ctx.rng)} nhé",
                             f"đặt giúp cái báo thức {when(ctx, t)}"))
            ctx.call("alarm.create", time=ctx.iso(t))
        else:
            ctx.say(ctx.pick(f"đặt báo thức sáng mai cho {me}", f"mai đặt giúp {me} cái báo thức gọi dậy",
                             "đặt cho cái báo thức đi", f"sáng mai {me} phải dậy sớm, đặt báo thức giùm"))
            ctx.ask("alarm.create", "time")
        return
    if case == "reminder":
        ctx.require("reminders")
        what = ctx.rng.choice(REMINDER_TEXTS)
        if given:
            t = clock(ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1])), ctx.rng.choice([8, 9, 14, 17, 19, 20, 21]),
                      ctx.rng.choice([0, 0, 30]))
            if t <= ctx.now + timedelta(minutes=20):
                t += timedelta(days=1)
            ctx.say(ctx.pick(f"nhắc {me} {what} lúc {when(ctx, t)}", f"{when(ctx, t)} nhắc {me} {what}"))
            ctx.call("reminders.create", content=what, time=ctx.iso(t))
        else:
            ctx.say(ctx.pick(f"nhắc {me} {what} nha", f"nhớ nhắc {me} {what}", f"tạo cái nhắc {what} cho {me}"))
            ctx.ask("reminders.create", "time")
        return
    if case == "transfer":
        wallet = own(ctx, "ewallet")
        person, query = contact(ctx, unique=True)
        name = query
        amount = ctx.rng.choice([50, 100, 150, 200, 250, 300, 500]) * 1000
        wallet["balance"] = amount + ctx.rng.randint(50, 900) * 1000
        who = spoken_name(name)
        if given:
            ctx.say(ctx.pick(f"chuyển {money(ctx, amount)} qua ví cho {who}", f"chuyển ví cho {who} {money(ctx, amount)}",
                             f"gửi {who} {money(ctx, amount)} bằng ví điện tử"))
            ctx.call("contacts.search", query=query)
            ctx.call("ewallet.transfer", contact_id=person["id"], amount=amount)
        else:
            ctx.say(ctx.pick(f"chuyển ví cho {who} chút tiền", f"gửi {who} ít tiền qua ví", f"chuyển tiền ví cho {who} {ctx.voice.please()}"))
            ctx.call("contacts.search", query=query)
            ctx.ask("ewallet.transfer", "amount")
        return
    ctx.require("home_energy")
    if given:
        kwh = ctx.rng.choice([150, 200, 250, 300, 350, 400, 500])
        unit = ctx.pick("số", "kWh", "ki lô oát giờ")
        ctx.say(ctx.pick(f"đặt cảnh báo khi dùng điện quá {say_int(kwh, ctx.rng)} {unit}",
                         f"xài điện vượt {say_int(kwh, ctx.rng)} {unit} thì báo {me}", f"cài ngưỡng cảnh báo điện {say_int(kwh, ctx.rng)} {unit}"))
        ctx.call("home_energy.set_alert", threshold_kwh=kwh)
    else:
        ctx.say(ctx.pick(f"đặt cho {me} cái cảnh báo tiền điện", "bật cảnh báo dùng điện giùm", "cài cảnh báo khi xài điện nhiều"))
        ctx.ask("home_energy.set_alert", "threshold_kwh")


REWARD_WORDS = {"Ly cà phê phin sữa đá miễn phí": "ly phin sữa đá", "Voucher giảm 50.000đ": "voucher giảm năm mươi nghìn",
                "Vé xem phim 2D miễn phí": "vé xem phim", "Combo bắp nước": "combo bắp nước", "Nâng hạng ghế nội địa": "nâng hạng ghế",
                "Voucher 200.000đ vé nội địa": "voucher hai trăm nghìn vé máy bay", "Mì ly + nước ngọt": "mì ly với nước ngọt",
                "Voucher 20.000đ": "voucher hai chục nghìn", "Voucher MinhMart 100.000đ": "voucher một trăm nghìn",
                "Voucher MinhMart 50.000đ": "voucher năm mươi nghìn"}
PROGRAM_WORDS = {"MinhMart": ["MinhMart", "MinhPoint"], "Cao Nguyên Coffee": ["Cao Nguyên"], "CineViệt": ["CineViệt"],
                 "Rồng Việt Air": ["Rồng Miles"], "Góc Phố 24h": ["Góc Phố 24h", "Góc Phố"]}


@template("loyalty", 1.0)
def h3_loyalty_redeem(ctx: Ctx):
    """Redeem points: a named reward when the points cover it (nothing when they do not), as many as the points
    allow, or ask which reward when none is named and several are affordable."""
    st = own(ctx, "loyalty")
    progs = [p for p in st.get("programs") or [] if p.get("merchant") in PROGRAM_WORDS and len(p.get("rewards") or []) >= 2
             and all(r.get("name") in REWARD_WORDS for r in p["rewards"])]
    if not progs:
        raise Skip("no known program")
    p = ctx.rng.choice(progs)
    spoken = ctx.rng.choice(PROGRAM_WORDS[p["merchant"]])
    hits = [x for x in st["programs"] if fold(spoken) in (fold(x.get("name")), fold(x.get("merchant")))
            or fold(spoken) in fold(x.get("name")) or fold(spoken) in fold(x.get("merchant"))]
    if len(hits) != 1:
        raise Skip("program name not unique")
    mode = ctx.rng.choices(["enough", "short", "many", "unnamed"], [3, 3, 2, 2])[0]
    rw = ctx.rng.choice(p["rewards"])
    word = REWARD_WORDS[rw["name"]]
    cost = rw["cost"]
    if mode == "enough":
        p["points"] = cost + ctx.rng.randint(0, cost // 50) * 10
    elif mode == "short":
        p["points"] = max(0, cost - ctx.rng.randint(1, max(1, cost // 20)) * 10)
    elif mode == "many":
        k = ctx.rng.choice([1, 2, 2, 3])
        p["points"] = k * cost + ctx.rng.randint(0, cost // 10 - 1) * 10 if cost >= 20 else k * cost
    else:
        p["points"] = max(r["cost"] for r in p["rewards"]) + ctx.rng.randint(0, 20) * 10
    if mode in ("enough", "short"):
        ctx.say(ctx.pick(f"đủ điểm {spoken} thì đổi {word}, không đủ thì thôi", f"đổi điểm {spoken} lấy {word}",
                         f"xem điểm {spoken} đủ đổi {word} chưa, đủ thì đổi luôn"))
    elif mode == "many":
        ctx.say(ctx.pick(f"đổi điểm {spoken} ra {word}, được mấy cái thì đổi hết mấy cái",
                         f"điểm {spoken} đổi được bao nhiêu {word} thì đổi hết"))
    else:
        ctx.say(ctx.pick(f"đổi điểm bên {spoken} đi", f"lấy điểm {spoken} đổi quà giùm", f"tích điểm {spoken} nhiều rồi, đổi đi"))
    res = ctx.call("loyalty.get_points", program=spoken)
    if len(res.get("programs") or []) != 1:
        raise Skip("get_points did not find one program")
    if mode == "unnamed":
        ctx.ask("loyalty.redeem", "reward_id")
        return
    n = p["points"] // cost if mode == "many" else int(p["points"] >= cost)
    for _ in range(n):
        ctx.call("loyalty.redeem", program=p["id"], reward_id=rw["id"])


BOOKS = {"Nguyễn Nhật Ánh": ["Mắt biếc", "Cho tôi xin một vé đi tuổi thơ", "Tôi thấy hoa vàng trên cỏ xanh"],
         "Paulo Coelho": ["Nhà giả kim", "Veronika quyết chết"], "Dale Carnegie": ["Đắc nhân tâm", "Quẳng gánh lo đi mà vui sống"],
         "Rosie Nguyễn": ["Tuổi trẻ đáng giá bao nhiêu", "Ta ba lô trên đất Á"], "Tô Hoài": ["Dế Mèn phiêu lưu ký"],
         "Nam Cao": ["Chí Phèo", "Lão Hạc"], "Haruki Murakami": ["Rừng Na Uy", "Kafka bên bờ biển"], "Nguyễn Du": ["Truyện Kiều"]}


@template("library", 0.9)
def h3_library_reserve(ctx: Ctx):
    """Reserve by title (act), by an author with one book (act) or several (ask), or a title with a fallback to
    another available book of the same author when it is out."""
    st = own(ctx, "library")
    authors = ctx.rng.sample(list(BOOKS), ctx.rng.randint(3, 5))
    mode = ctx.rng.choices(["title", "author_one", "author_many", "fallback"], [3, 2, 3, 2])[0]
    books = []
    for i, author in enumerate(authors):
        titles = BOOKS[author]
        if i == 0 and mode == "author_one":
            titles = [ctx.rng.choice(titles)]
        elif i == 0 and mode in ("author_many", "fallback"):
            if len(titles) < 2:
                raise Skip("one-book author")
            titles = ctx.rng.sample(titles, ctx.rng.randint(2, len(titles)) if mode == "author_many" else 2)
        elif i > 0:
            titles = ctx.rng.sample(titles, ctx.rng.randint(1, len(titles)))
        books += [(t, author) for t in titles]
    ctx.rng.shuffle(books)
    ids = make_ids(ctx, ["book"], len(books))
    st["books"] = [{"id": i, "title": t, "author": a, "available": ctx.chance(0.7)} for i, (t, a) in zip(ids, books)]
    st["reservations"] = []
    author = authors[0]
    mine = [b for b in st["books"] if b["author"] == author]
    me = ctx.voice.me()
    if mode == "title":
        b = ctx.rng.choice(mine)
        ctx.say(ctx.pick(f"đặt giữ cuốn {b['title']} ở thư viện", f"mượn trước cho {me} cuốn {b['title']}",
                         f"giữ giùm cuốn {b['title']}, mai {me} qua lấy"))
        if len(ctx.call("library.search", query=b["title"]).get("books") or []) != 1:
            raise Skip("title not unique")
        ctx.call("library.reserve", book_id=b["id"])
    elif mode in ("author_one", "author_many"):
        for b in mine:
            b["available"] = True
        ctx.say(ctx.pick(f"đặt giữ một cuốn của {author}", f"thư viện có sách của {author} thì giữ cho {me} một cuốn",
                         f"mượn trước một cuốn của {author} giùm"))
        if len(ctx.call("library.search", query=author).get("books") or []) != len(mine):
            raise Skip("author search finds other books")
        if mode == "author_one":
            ctx.call("library.reserve", book_id=mine[0]["id"])
        else:
            ctx.ask("library.reserve", "book_id")
    else:
        b, other = mine
        b["available"] = ctx.chance(0.5)
        other["available"] = True
        ctx.say(ctx.pick(f"đặt giữ cuốn {b['title']}, hết rồi thì lấy cuốn khác cùng tác giả",
                         f"giữ cho {me} cuốn {b['title']}, nếu đang có người mượn thì đặt cuốn khác của {author}"))
        ctx.call("library.search", query=b["title"])
        if b["available"]:
            ctx.call("library.reserve", book_id=b["id"])
        else:
            ctx.call("library.search", query=author)
            ctx.call("library.reserve", book_id=other["id"])


# -- B. conditions on tool results ---------------------------------------------------------------------------------
BILL_WORDS = {"electricity": ["tiền điện"], "water": ["tiền nước"], "internet": ["tiền mạng", "tiền internet", "tiền wifi"],
              "tv": ["tiền truyền hình", "tiền truyền hình cáp"], "phone": ["tiền điện thoại", "cước điện thoại"]}


def _bill(ctx: Ctx, st: dict) -> tuple[dict, str]:
    bills = [b for b in st.get("bills") or [] if b.get("type") in BILL_WORDS and sum(x.get("type") == b["type"] for x in st["bills"]) == 1]
    if not bills:
        raise Skip("no bill of a unique type")
    b = ctx.rng.choice(bills)
    b["paid"] = False
    b.pop("paid_with", None)
    return b, ctx.rng.choice(BILL_WORDS[b["type"]])


@template("bill_payment", 1.6)
def h3_bill_wallet(ctx: Ctx):
    """Pay a bill by wallet when the balance covers it (often a near miss either way), else by bank or not at all,
    with the follow-up of the branch taken."""
    bills = own(ctx, "bill_payment")
    wallet = own(ctx, "ewallet")
    b, word = _bill(ctx, bills)
    amount = b["amount"]
    gap = ctx.rng.choice([ctx.rng.randint(1, 40) * 1000, ctx.rng.randint(1, 9) * 100, ctx.rng.randint(50, 600) * 1000])
    enough = ctx.chance(0.5)
    wallet["balance"] = amount + gap if enough else max(0, amount - gap)
    if enough and ctx.chance(0.15):  # exactly enough
        wallet["balance"] = amount
    style = ctx.rng.choices(["fallback", "only_if", "two_ways"], [4, 3, 3])[0]
    me = ctx.voice.me()
    who, send = message_to(ctx) if style in ("fallback", "two_ways") or ctx.chance(0.5) else (None, None)
    later = None
    if style == "two_ways":
        ctx.require("reminders")
        later = clock(ctx.now, 20) if ctx.now.hour < 19 else clock(ctx.now + timedelta(days=1), 8)
    tell = f" rồi nhắn {who} là đã đóng" if who else ""
    if style == "fallback":
        ctx.say(ctx.pick(f"trả {word} bằng ví, ví không đủ thì trả bằng ngân hàng{tell}",
                         f"đóng {word} bằng ví điện tử {ctx.voice.please()}, thiếu thì lấy ngân hàng{tell}",
                         f"{word} tháng này trả bằng ví nha, ví mà không đủ thì trừ qua ngân hàng{tell}"))
    elif style == "only_if":
        ctx.say(ctx.pick(f"nếu ví còn đủ thì trả {word} bằng ví{tell}, không đủ thì thôi để {me} tính sau",
                         f"ví đủ tiền thì đóng {word}{tell}, còn thiếu thì khoan đóng",
                         f"xem ví có đủ trả {word} không, đủ thì trả luôn{tell}"))
    else:
        ctx.say(ctx.pick(f"nếu ví đủ thì trả {word} bằng ví{tell}, còn thiếu thì trả bằng ngân hàng và nhắc {me} {when(ctx, later)} nạp tiền vào ví",
                         f"{word} á, ví đủ thì trả bằng ví{tell}, không đủ thì lấy ngân hàng trả rồi {when(ctx, later)} nhắc {me} nạp ví"))
    ctx.call("bill_payment.list_bills")
    ctx.call("ewallet.get_balance")
    if wallet["balance"] >= amount:
        ctx.call("bill_payment.pay", bill_id=b["id"], source="ewallet")
    elif style == "only_if":
        return
    else:
        ctx.call("bill_payment.pay", bill_id=b["id"], source="bank")
        if style == "two_ways":  # the message belongs to the wallet branch
            ctx.call("reminders.create", content="nạp tiền vào ví", time=ctx.iso(later))
            return
    if send:
        send(f"đã đóng {word} rồi")


@template("banking", 1.0)
def h3_bank_condition(ctx: Ctx):
    """Transfer from the current account when its balance is above a threshold, a smaller amount (or nothing)
    otherwise."""
    st = own(ctx, "banking")
    accounts = [a for a in st.get("accounts") or [] if "thanh toan" in fold(a.get("name"))]
    bens = [b for b in st.get("beneficiaries") or [] if b.get("name")]
    if not accounts or not bens:
        raise Skip("no current account or beneficiary")
    acc = accounts[0]
    ben = ctx.rng.choice(bens)
    name = ben["name"].replace("Chủ nhà - ", "chủ nhà ")
    limit = ctx.rng.choice([3, 5, 8, 10, 15, 20]) * 1_000_000
    above = ctx.chance(0.5)
    acc["balance"] = limit + ctx.rng.randint(1, 60) * 100_000 if above else max(0, limit - ctx.rng.randint(1, 60) * 100_000)
    big = ctx.rng.choice([1, 2, 3]) * 1_000_000
    small = ctx.rng.choice([300, 500, 800]) * 1000
    otherwise = ctx.chance(0.5)
    rest = f", không thì chuyển {say_money(small, ctx.rng)} thôi" if otherwise else ", không thì thôi"
    ctx.say(ctx.pick(f"tài khoản thanh toán còn trên {say_money(limit, ctx.rng)} thì chuyển {money(ctx, big)} cho {name}{rest}",
                     f"nếu số dư tài khoản thanh toán hơn {say_money(limit, ctx.rng)} thì chuyển cho {name} {money(ctx, big)}{rest}"))
    ctx.call("banking.get_balance")
    if not above and not otherwise:
        return
    ctx.call("banking.list_beneficiaries")
    ctx.call("banking.transfer", from_account_id=acc["id"], beneficiary_id=ben["id"], amount=big if above else small)


RAIN = [("mưa rào", True), ("mưa", True), ("mưa dông", True), ("nắng", False), ("nhiều mây", False), ("nắng nhẹ", False)]
EVENTS = ["đá bóng", "chạy bộ", "đi dã ngoại", "đạp xe", "cắm trại", "tập thể dục ngoài công viên"]


def _forecast(ctx: Ctx, st: dict, day: datetime, rain: bool) -> None:
    loc = (ctx.profile.get("city") or "").strip() or next((f.get("location") for f in st.get("forecast") or []), "Hà Nội")
    forecast = []
    for d in range(6):
        dt = ctx.now + timedelta(days=d)
        cond, wet = ctx.rng.choice([r for r in RAIN if r[1] == rain]) if ymd(dt) == ymd(day) else ctx.rng.choice(RAIN)
        lo = ctx.rng.randint(18, 26)
        forecast.append({"location": loc, "date": ymd(dt), "condition": cond, "rain": wet, "temp_min": lo, "temp_max": lo + ctx.rng.randint(3, 8)})
    st["forecast"] = forecast


@template("weather", 1.4)
def h3_weather_branch(ctx: Ctx):
    """'Mai mưa thì X, không thì Y / thôi', with rain drawn half of the time."""
    st = own(ctx, "weather")
    case = ctx.rng.choices(["remind", "alarm", "cancel_or_tell"], [3, 3, 4])[0]
    day = ctx.now + timedelta(days=1 if case == "alarm" else ctx.rng.choice([1, 1, 1, 2, 3]))
    rain = ctx.chance(0.5)
    _forecast(ctx, st, day, rain)
    dword = say_day(ctx.now, day, ctx.rng)
    me = ctx.voice.me()
    if case == "remind":
        ctx.require("reminders")
        what = ctx.pick("mang áo mưa", "mang ô", "cất đồ phơi ngoài sân", "mang theo áo khoác", "đi làm sớm")
        t = clock(day, ctx.rng.choice([6, 6, 7]), ctx.rng.choice([0, 15, 30]))
        ctx.say(ctx.pick(f"nếu {dword} mưa thì nhắc {me} {what} lúc {say_time(t.hour, t.minute, ctx.rng)} {dword}, không mưa thì thôi",
                         f"{dword} trời mưa thì {say_time(t.hour, t.minute, ctx.rng)} nhắc {me} {what} nha, nắng thì khỏi"))
        ctx.call("weather.get_forecast", date=ymd(day))
        if rain:
            ctx.call("reminders.create", content=what, time=ctx.iso(t))
        return
    if case == "alarm":
        alarms = own(ctx, "alarm")
        times = sorted(ctx.rng.sample([(5, 0), (5, 30), (6, 0), (6, 15), (6, 30), (7, 0), (7, 30)], ctx.rng.randint(1, 3)))
        ids = make_ids(ctx, ["alm"], len(times))
        alarms["alarms"] = [{"id": i, "time": ctx.iso(clock(day, h, m)), "label": ctx.pick("đi làm", "dậy", "tập thể dục"),
                             "repeat": "once", "enabled": True}
                            for i, (h, m) in zip(ids, times)]
        a = ctx.rng.choice(alarms["alarms"])
        old = datetime.fromisoformat(a["time"])
        shift = ctx.rng.choice([15, 30, 30, 45, 60])
        earlier = ctx.chance(0.6)
        new = old - timedelta(minutes=shift) if earlier else old + timedelta(minutes=shift)
        sw = say_minutes(shift, ctx)
        ctx.say(ctx.pick(f"nếu {dword} mưa thì dời báo thức {say_time(old.hour, old.minute, ctx.rng)} {'sớm' if earlier else 'muộn'} {sw}, không mưa thì giữ nguyên",
                         f"{dword} mà mưa thì cái báo thức {say_time(old.hour, old.minute, ctx.rng)} cho {'sớm' if earlier else 'trễ'} hơn {sw}, không thì để vậy"))
        ctx.call("weather.get_forecast", date=ymd(day))
        if rain:
            ctx.call("alarm.list")
            ctx.call("alarm.update", alarm_id=a["id"], time=ctx.iso(new))
        return
    cal = own(ctx, "calendar")
    title = ctx.rng.choice(EVENTS)
    start = clock(day, ctx.rng.choice([6, 7, 8, 15, 16, 17]), ctx.rng.choice([0, 30]))
    ids = make_ids(ctx, ["evt"], 3)
    others = ctx.rng.sample(["họp team", "khám răng", "học tiếng Anh", "cà phê với Lan"], 2)
    cal["events"] = [{"id": ids[0], "title": title, "start": ctx.iso(start), "end": ctx.iso(start + timedelta(hours=1)),
                      "location": ctx.pick("Sân bóng Mini", "Công viên Thống Nhất", "Hồ Tây", ""), "status": "confirmed"}]
    for i, t in zip(ids[1:], others):
        s = clock(ctx.now + timedelta(days=ctx.rng.randint(0, 4)), ctx.rng.choice([9, 10, 14, 19]))
        cal["events"].append({"id": i, "title": t, "start": ctx.iso(s), "end": ctx.iso(s + timedelta(hours=1)), "location": "", "status": "confirmed"})
    ctx.rng.shuffle(cal["events"])
    who, send = message_to(ctx)
    # the message is what is said after "là"
    message = ctx.pick(f"{title} vẫn như cũ", f"vẫn {title}" if title.startswith("đi ") else f"vẫn đi {title}")
    if message.endswith("như cũ"):
        ctx.say(f"{dword} mưa thì huỷ lịch {title} {dword}, không mưa thì nhắn {who} là {message}")
    else:
        ctx.say(f"xem {dword} có mưa không, mưa thì xoá lịch {title}, còn không thì nhắn {who} là {message}")
    ctx.call("weather.get_forecast", date=ymd(day))
    if rain:
        ctx.call("calendar.list_events")
        ctx.call("calendar.cancel_event", event_id=ids[0])
    else:
        send(message)


@template("door_lock", 1.0)
def h3_door_check(ctx: Ctx):
    """Lock a door if it is open (then tell someone), or lock every open door; only the read when all is locked."""
    st = own(ctx, "door_lock")
    locks = unique_names([x for x in st.get("locks") or [] if x.get("name")])
    if len(locks) < 3:
        raise Skip("too few locks")
    for x in st["locks"]:
        x["locked"] = True
    mode = ctx.pick("one", "one", "all")
    if mode == "one":
        lock = ctx.rng.choice(locks)
        lock["locked"] = not ctx.chance(0.5)
        if ctx.chance(0.3):
            ctx.rng.choice([x for x in locks if x is not lock])["locked"] = False
        who, send = message_to(ctx) if ctx.chance(0.5) else (None, None)
        tell = f", rồi nhắn {who} là đã khoá {lock['name']}" if who else ""
        ctx.say(ctx.pick(f"{lock['name']} còn mở thì khoá lại{tell}", f"xem {lock['name']} khoá chưa, chưa thì khoá luôn{tell}",
                         f"kiểm tra {lock['name']}, nếu đang mở thì khoá giùm{tell}"))
        ctx.call("door_lock.list_locks")
        if not lock["locked"]:
            ctx.call("door_lock.set_lock", lock_id=lock["id"], locked=True)
            if send:
                send(f"đã khoá {lock['name']} rồi")
        return
    open_ = ctx.rng.sample(locks, ctx.rng.choice([0, 1, 2, 2, 3]))
    for x in open_:
        x["locked"] = False
    ctx.say(ctx.pick("cửa nào đang mở thì khoá hết lại", "khoá hết mấy cửa còn mở giùm", "kiểm tra cửa nẻo, cái nào chưa khoá thì khoá lại"))
    ctx.call("door_lock.list_locks")
    for x in st["locks"]:
        if x in open_:
            ctx.call("door_lock.set_lock", lock_id=x["id"], locked=True)


def _home(ctx: Ctx) -> dict:
    st = own(ctx, "smart_home")
    devices = [d for d in st.get("devices") or [] if d.get("type") in ("light", "fan", "climate") and d.get("room")]
    if len(devices) < 5:
        raise Skip("too few devices")
    return st


@template("smart_home", 1.2)
def h3_device_if(ctx: Ctx):
    """A device action that depends on its current state, or a room said then corrected."""
    st = _home(ctx)
    devices = st["devices"]
    case = ctx.rng.choices(["ac_if_off", "light_if_on", "fan_then_ac", "correction"], [3, 3, 2, 2])[0]
    me = ctx.voice.me()
    if case == "ac_if_off":
        acs = [d for d in devices if d["type"] == "climate"]
        if not acs:
            raise Skip("no AC")
        ac = ctx.rng.choice(acs)
        on = ctx.chance(0.5)
        ac["state"] = {"mode": "cool", "temperature": ctx.rng.choice([25, 26, 27])} if on else {"mode": "off"}
        temp = ctx.rng.choice([24, 25, 26, 27, 28])
        ctx.say(ctx.pick(f"nếu {ac['name']} đang tắt thì bật lên {say_int(temp, ctx.rng)} độ, bật rồi thì thôi",
                         f"{ac['name']} chưa bật thì bật {say_int(temp, ctx.rng)} độ giùm, đang chạy rồi thì để vậy"))
        ctx.call("smart_home.get_status")
        if not on:
            ctx.call("smart_home.climate_set", device_id=ac["id"], mode="cool", temperature=temp)
        return
    if case == "light_if_on":
        lights = [d for d in devices if d["type"] == "light"]
        light = ctx.rng.choice(lights)
        on = ctx.chance(0.5)
        light["state"] = {"power": "on", "brightness": ctx.rng.choice([40, 60, 100])} if on else {"power": "off", "brightness": 100}
        ctx.say(ctx.pick(f"{light['name']} còn sáng thì tắt giùm", f"xem {light['name']} có đang bật không, bật thì tắt đi",
                         f"nếu {light['name']} còn mở thì tắt giúp {me}"))
        ctx.call("smart_home.get_status")
        if on:
            ctx.call("smart_home.light_set", device_id=light["id"], power="off")
        return
    if case == "fan_then_ac":
        pairs = [(f, a) for f in devices if f["type"] == "fan" for a in devices if a["type"] == "climate" and a["room"] == f["room"]]
        if not pairs:
            raise Skip("no room with a fan and an AC")
        fan, ac = ctx.rng.choice(pairs)
        on = ctx.chance(0.5)
        fan["state"] = {"power": "on" if on else "off", "speed": ctx.rng.choice([1, 2, 3])}
        ac["state"] = {"mode": "off"}
        temp = ctx.rng.choice([25, 26, 27])
        ctx.say(ctx.pick(f"{fan['name']} đang chạy thì tắt đi, rồi bật {ac['name']} {say_int(temp, ctx.rng)} độ",
                         f"bật {ac['name']} {say_int(temp, ctx.rng)} độ, quạt trong đó mà đang bật thì tắt luôn"))
        ctx.call("smart_home.get_status")
        if on:
            ctx.call("smart_home.fan_set", device_id=fan["id"], power="off")
        ctx.call("smart_home.climate_set", device_id=ac["id"], mode="cool", temperature=temp)
        return
    lights = unique_names([d for d in devices if d["type"] == "light"], "room")
    if len(lights) < 2:
        raise Skip("too few rooms")
    wrong, right = ctx.rng.sample(lights, 2)
    for d in (wrong, right):
        d["state"] = {"power": "off", "brightness": 100}
    fix = ctx.pick("à nhầm", "à không", "ấy nhầm", "à mà không phải")
    ctx.say(ctx.pick(f"bật đèn {wrong['room']}, {fix}, {right['room']}", f"mở đèn {wrong['room']} giùm, {fix}, đèn {right['room']} mới đúng"))
    ctx.call("smart_home.get_status")
    ctx.call("smart_home.light_set", device_id=right["id"], power="on")


# -- C. choosing by a criterion -----------------------------------------------------------------------------------
@template("smart_home", 1.0)
def h3_lights_except(ctx: Ctx):
    """'Tắt hết đèn tầng N, trừ phòng nào đang bật quạt / điều hoà': only the lights of the other rooms."""
    st = _home(ctx)
    devices = st["devices"]
    floors = sorted({d.get("floor") for d in devices if d["type"] == "light" and d.get("floor") is not None})
    floors = [f for f in floors if sum(d["type"] == "light" and d.get("floor") == f for d in devices) >= 2]
    if not floors:
        raise Skip("no floor with two lights")
    floor = ctx.rng.choice(floors)
    kind = ctx.pick("fan", "climate")
    word = "quạt" if kind == "fan" else ctx.pick("điều hoà", "máy lạnh")
    for d in devices:
        if d["type"] == "light":
            d["state"] = {"power": "on" if d.get("floor") == floor or ctx.chance(0.5) else "off", "brightness": 100}
        elif d["type"] == "fan":
            d["state"] = {"power": "off", "speed": 2}
        elif d["type"] == "climate":
            d["state"] = {"mode": "off"}
    rooms = [d for d in devices if d["type"] == kind and d.get("floor") == floor]
    on_rooms = set()
    for d in ctx.rng.sample(rooms, ctx.rng.randint(0, len(rooms))):
        d["state"] = {"power": "on", "speed": 2} if kind == "fan" else {"mode": "cool", "temperature": 26}
        on_rooms.add(d["room"])
    off = [d for d in devices if d["type"] == "light" and d.get("floor") == floor and d["room"] not in on_rooms]
    if not off:
        raise Skip("nothing to turn off")
    fw = say_int(floor, ctx.rng, 0.6)
    ctx.say(ctx.pick(f"tắt hết đèn tầng {fw}, trừ phòng nào đang bật {word} thì để nguyên",
                     f"tắt hết đèn tầng {fw} đi, phòng nào đang chạy {word} thì cứ để đèn đó",
                     f"tầng {fw} tắt hết đèn giùm, chỗ nào đang mở {word} thì chừa ra"))
    ctx.call("smart_home.get_status")
    for d in off:
        ctx.call("smart_home.light_set", device_id=d["id"], power="off")


ROUTES = {("HAN", "SGN"): 130, ("SGN", "HAN"): 130, ("HAN", "DAD"): 80, ("DAD", "HAN"): 80, ("SGN", "DAD"): 85,
          ("HAN", "HUI"): 70, ("SGN", "PQC"): 60, ("HAN", "CXR"): 110, ("SGN", "HPH"): 125, ("HAN", "DLI"): 105,
          ("SGN", "HUI"): 85, ("HAN", "PQC"): 125, ("SGN", "VII"): 105, ("DAD", "SGN"): 85}
CITY = {"HAN": ["Hà Nội"], "SGN": ["Sài Gòn", "thành phố Hồ Chí Minh"], "DAD": ["Đà Nẵng"], "HUI": ["Huế"], "PQC": ["Phú Quốc"],
        "CXR": ["Nha Trang"], "DLI": ["Đà Lạt"], "HPH": ["Hải Phòng"], "VII": ["Vinh"]}
AIRLINES = [("Rồng Việt Air", "RV"), ("JetXanh", "JX"), ("Sen Air", "SA")]
SLOTS = [(6, 0), (6, 45), (7, 15), (8, 30), (9, 5), (10, 20), (11, 35), (13, 5), (14, 40), (15, 50), (17, 10), (18, 25),
         (19, 35), (20, 45), (21, 15)]


@template("flights", 1.2)
def h3_flight_pick(ctx: Ctx):
    """Search a route and book the flight a criterion picks (cheapest, earliest, latest, arriving before, leaving
    after, under a price); only the search when nothing qualifies."""
    st = own(ctx, "flights")
    (o, d), dur = ctx.rng.choice(list(ROUTES.items()))
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 4, 5, 7, 9]))
    n = ctx.rng.randint(3, 6)
    slots = sorted(ctx.rng.sample(SLOTS, n))
    prices = ctx.rng.sample(range(89, 350), n)
    rows = []
    for (h, m), p in zip(slots, prices):
        dep = clock(day, h, m)
        arr = dep + timedelta(minutes=dur + ctx.rng.choice([-5, 0, 0, 5, 10]))
        airline, code = ctx.rng.choice(AIRLINES)
        rows.append({"origin": o, "destination": d, "date": ymd(day), "depart": hm(dep), "arrive": hm(arr),
                     "airline": airline, "price": p * 10_000, "flight_no": f"{code}{ctx.rng.randint(100, 1999)}"})
    for _ in range(ctx.rng.randint(1, 3)):  # other days and routes
        (o2, d2), dur2 = ctx.rng.choice(list(ROUTES.items()))
        day2 = day + timedelta(days=ctx.rng.choice([-1, 1, 2])) if (o2, d2) == (o, d) else day
        h, m = ctx.rng.choice(SLOTS)
        dep = clock(day2, h, m)
        airline, code = ctx.rng.choice(AIRLINES)
        rows.append({"origin": o2, "destination": d2, "date": ymd(day2), "depart": hm(dep), "arrive": hm(dep + timedelta(minutes=dur2)),
                     "airline": airline, "price": ctx.rng.randint(89, 350) * 10_000, "flight_no": f"{code}{ctx.rng.randint(100, 1999)}"})
    ctx.rng.shuffle(rows)
    ids = make_ids(ctx, ["fl"], len(rows))
    st["flights"] = [dict(id=i, **r) for i, r in zip(ids, rows)]
    st["bookings"] = []
    mine = [f for f in st["flights"] if (f["origin"], f["destination"], f["date"]) == (o, d, ymd(day))]
    crit = ctx.rng.choices(["cheapest", "earliest", "latest", "arrive_before", "depart_after", "under"], [3, 2, 1, 2, 2, 2])[0]
    if crit == "cheapest":
        pick = min(mine, key=lambda f: f["price"])
        phrase = ctx.pick("lấy chuyến rẻ nhất", "chuyến nào rẻ nhất thì đặt", "chọn vé rẻ nhất trong ngày")
    elif crit == "earliest":
        pick = min(mine, key=lambda f: f["depart"])
        phrase = ctx.pick("lấy chuyến sớm nhất", "chuyến bay sớm nhất trong ngày", "bay càng sớm càng tốt")
    elif crit == "latest":
        pick = max(mine, key=lambda f: f["depart"])
        phrase = ctx.pick("lấy chuyến muộn nhất", "chuyến cuối cùng trong ngày")
    elif crit == "arrive_before":
        h = ctx.rng.randint(9, 20)
        ok = [f for f in mine if f["arrive"] < f"{h:02d}:00"]
        if not ok or len(ok) == len(mine):
            raise Skip("criterion keeps all or none")
        pick = min(ok, key=lambda f: f["price"])
        phrase = ctx.pick(f"phải tới nơi trước {say_time(h, 0, ctx.rng)}, trong mấy chuyến đó lấy chuyến rẻ nhất",
                          f"chuyến nào đến trước {say_time(h, 0, ctx.rng)} mà rẻ nhất thì lấy")
    elif crit == "depart_after":
        h = ctx.rng.randint(9, 19)
        ok = [f for f in mine if f["depart"] >= f"{h:02d}:00"]
        if not ok or len(ok) == len(mine):
            raise Skip("criterion keeps all or none")
        pick = min(ok, key=lambda f: f["depart"])
        phrase = ctx.pick(f"bay sau {say_time(h, 0, ctx.rng)}, lấy chuyến sớm nhất sau giờ đó",
                          f"{ctx.voice.me()} bận tới {say_time(h, 0, ctx.rng)}, đặt chuyến đầu tiên sau giờ đó")
    else:
        cheapest = sorted(f["price"] for f in mine)
        limit = cheapest[0] // 100_000 * 100_000 + (100_000 if ctx.chance(0.5) else 0)  # one flight under it, or none
        ok = [f for f in mine if f["price"] < limit]
        if len(ok) > 1:
            raise Skip("several under the limit")
        pick = ok[0] if ok else None
        phrase = f"có chuyến nào dưới {say_money(limit, ctx.rng)} thì đặt, không có thì thôi"
    pax = ctx.rng.choice([1, 1, 1, 2, 2, 3])
    seats = ctx.pick(f"{say_int(pax, ctx.rng, 0.9)} vé", f"cho {say_int(pax, ctx.rng, 0.9)} người") if pax > 1 else ctx.pick("một vé", "một chỗ")
    ctx.say(ctx.pick(f"đặt {seats} máy bay từ {ctx.rng.choice(CITY[o])} đi {ctx.rng.choice(CITY[d])} {say_day(ctx.now, day, ctx.rng)}, {phrase}",
                     f"{say_day(ctx.now, day, ctx.rng)} {ctx.voice.me()} bay {ctx.rng.choice(CITY[o])} đi {ctx.rng.choice(CITY[d])}, đặt {seats}, {phrase}"))
    ctx.call("flights.search", origin=o, destination=d, date=ymd(day))
    if pick is not None:
        ctx.call("flights.book", flight_id=pick["id"], passengers=pax)


@template("bill_payment", 1.0)
def h3_bills_due(ctx: Ctx):
    """Pay by bank every unpaid bill due by a day said (or two bills named): all of them, not the first."""
    st = own(ctx, "bill_payment")
    bills = [b for b in st.get("bills") or [] if b.get("type") in BILL_WORDS]
    bills = [b for b in bills if sum(x.get("type") == b["type"] for x in bills) == 1]
    if len(bills) < 3:
        raise Skip("too few bills")
    st["bills"] = bills
    for b in bills:
        b["due_date"] = ymd(ctx.now + timedelta(days=ctx.rng.randint(0, 14)))
        b["paid"] = ctx.chance(0.2)
        b.pop("paid_with", None)
    if ctx.chance(0.4):
        two = ctx.rng.sample(bills, 2)
        for b in two:
            b["paid"] = False
        w1, w2 = (ctx.rng.choice(BILL_WORDS[b["type"]]) for b in two)
        ctx.say(ctx.pick(f"trả {w1} với {w2} bằng ngân hàng", f"đóng luôn {w1} và {w2} qua tài khoản ngân hàng"))
        ctx.call("bill_payment.list_bills")
        for b in two:
            ctx.call("bill_payment.pay", bill_id=b["id"], source="bank")
        return
    cut = ctx.now + timedelta(days=ctx.rng.randint(2, 7))
    due = [b for b in bills if not b["paid"] and b["due_date"] <= ymd(cut)]
    if not due or len(due) == sum(not b["paid"] for b in bills):
        raise Skip("criterion keeps all or none")
    by = say_day(ctx.now, cut, ctx.rng)
    ctx.say(ctx.pick(f"hoá đơn nào hết hạn từ giờ tới {by} thì trả hết bằng ngân hàng",
                     f"trả hết mấy hoá đơn chưa đóng có hạn trước hoặc đúng {by}, lấy tiền ngân hàng"))
    ctx.call("bill_payment.list_bills")
    for b in due:
        ctx.call("bill_payment.pay", bill_id=b["id"], source="bank")


@template("subscriptions", 0.7)
def h3_subscription_pick(ctx: Ctx):
    """Cancel the active subscription a criterion picks (most expensive, cheapest, all above a price)."""
    st = own(ctx, "subscriptions")
    subs = [s for s in st.get("subscriptions") or [] if s.get("name")]
    if len(subs) < 3:
        raise Skip("too few subscriptions")
    prices = ctx.rng.sample(range(2, 60), len(subs))
    for s, p in zip(subs, prices):
        s["price"] = p * 5000
        s["cycle"] = "monthly"
        s["status"] = "paused" if ctx.chance(0.2) else "active"
    active = [s for s in subs if s["status"] == "active"]
    if len(active) < 2:
        raise Skip("too few active")
    crit = ctx.pick("max", "min", "above")
    if crit == "max":
        picks = [max(active, key=lambda s: s["price"])]
        ctx.say(ctx.pick("trong mấy gói đang dùng, huỷ gói đắt nhất", "gói nào đang trả tiền nhiều nhất thì huỷ đi"))
    elif crit == "min":
        picks = [min(active, key=lambda s: s["price"])]
        ctx.say(ctx.pick("huỷ cái gói rẻ nhất đang dùng", "gói nào đang chạy mà rẻ nhất thì huỷ"))
    else:
        limit = ctx.rng.choice([50, 100, 150]) * 1000
        picks = [s for s in active if s["price"] > limit]
        if not picks or len(picks) == len(active):
            raise Skip("criterion keeps all or none")
        ctx.say(ctx.pick(f"gói nào đang dùng mà trên {say_money(limit, ctx.rng)} một tháng thì huỷ hết",
                         f"huỷ hết các gói đăng ký giá hơn {say_money(limit, ctx.rng)}"))
    ctx.call("subscriptions.list")
    for s in picks:
        ctx.call("subscriptions.cancel", subscription_id=s["id"])


# -- D. time arithmetic -------------------------------------------------------------------------------------------
TITLES = ["họp phụ huynh", "khám răng", "họp team", "phỏng vấn", "cà phê với gia đình", "học nhóm", "tiệc sinh nhật Lan",
          "tiêm phòng cho bé", "gặp khách hàng", "xem phim với Hương"]
ITEMS = ["mang hồ sơ", "chuẩn bị tài liệu", "mang laptop", "mua quà", "đổ xăng", "mang sổ tiêm", "in hợp đồng"]


def _events(ctx: Ctx, cal: dict, n: int = 3, min_ahead: int = 0) -> tuple[dict, datetime]:
    titles = ctx.rng.sample(TITLES, n)
    ids = make_ids(ctx, ["evt"], n)
    events = []
    for i, t in zip(ids, titles):
        day = ctx.now + timedelta(days=ctx.rng.randint(min_ahead, 4))
        s = clock(day, ctx.rng.randint(8, 20), ctx.rng.choice([0, 0, 15, 30, 45]))
        events.append({"id": i, "title": t, "start": ctx.iso(s), "end": ctx.iso(s + timedelta(hours=1)),
                       "location": ctx.pick("", "Văn phòng", "Nha khoa An Bình", "Trường Tiểu học Lê Văn Tám"), "status": "confirmed"})
    cal["events"] = events
    e = events[0]
    ctx.rng.shuffle(events)
    return e, datetime.fromisoformat(e["start"])


@template("calendar", 1.5)
def h3_event_offset(ctx: Ctx):
    """A reminder or an alarm N minutes / hours before an event read from the calendar."""
    cal = own(ctx, "calendar")
    e, start = _events(ctx, cal)
    offset = ctx.rng.choice([10, 15, 20, 30, 30, 45, 60, 60, 90, 120, 180])
    t = start - timedelta(minutes=offset)
    if t <= ctx.now + timedelta(minutes=10):
        raise Skip("too soon")
    day = say_day(ctx.now, start, ctx.rng)
    ow = say_minutes(offset, ctx)
    me = ctx.voice.me()
    if ctx.chance(0.6):
        ctx.require("reminders")
        item = ctx.rng.choice(ITEMS)
        ctx.say(ctx.pick(f"nhắc {me} {item} trước buổi {e['title']} {day} {ow}", f"trước giờ {e['title']} {day} {ow} thì nhắc {me} {item}",
                         f"{e['title']} {day} á, nhắc {me} {item} trước đó {ow}"))
        ctx.call("calendar.list_events")
        ctx.call("reminders.create", content=item, time=ctx.iso(t))
    else:
        ctx.require("alarm")
        ctx.say(ctx.pick(f"đặt báo thức trước lịch {e['title']} {day} {ow}", f"đặt cho {me} cái báo thức {ow} trước buổi {e['title']} {day}"))
        ctx.call("calendar.list_events")
        ctx.call("alarm.create", time=ctx.iso(t))


@template("calendar", 0.8)
def h3_task_before_event(ctx: Ctx):
    """A task due at a said hour the day (or two days) before an event."""
    cal = own(ctx, "calendar")
    ctx.require("tasks")
    e, start = _events(ctx, cal, min_ahead=2)
    back = ctx.pick(1, 1, 2)
    h = ctx.rng.choice([8, 9, 17, 20, 21])
    due = clock(start - timedelta(days=back), h)
    if due <= ctx.now:
        raise Skip("due in the past")
    item = ctx.rng.choice(ITEMS)
    before = ctx.pick("hôm trước", "ngày hôm trước", "trước một ngày") if back == 1 else ctx.pick("hai hôm trước", "trước hai ngày")
    first = f"thêm việc {item} cho buổi {e['title']}, hạn {say_time(h, 0, ctx.rng)} {before}"
    second = f"tạo việc {item}, hạn là {say_time(h, 0, ctx.rng)} {before} buổi {e['title']}"
    said = ctx.pick(first, second)
    ctx.say(said)
    ctx.call("calendar.list_events")
    # the title is the task as said, with what it is for when that is said with it (train titles keep it:
    # "Chuẩn bị tài liệu đào tạo an toàn", "Kiểm tra lại phòng tiếp khách sau khi robot dọn")
    ctx.call("tasks.add", title=f"{item} cho buổi {e['title']}" if said == first else item, due=ctx.iso(due))


PLACES = {"Hà Nội": ["Bệnh viện Bạch Mai", "Nhà hát Lớn", "Công viên Thống Nhất", "Bến xe Mỹ Đình", "Sân bay Nội Bài", "Hồ Gươm"],
          "TP.HCM": ["Sân bay Tân Sơn Nhất", "Chợ Bến Thành", "Ga Sài Gòn", "Bệnh viện Chợ Rẫy", "Nhà thờ Đức Bà"],
          "Đà Nẵng": ["Bệnh viện Đà Nẵng", "Cầu Rồng", "Sân bay Đà Nẵng", "Chợ Hàn", "Bãi biển Mỹ Khê"],
          "Cần Thơ": ["Bến Ninh Kiều", "Sân bay Cần Thơ", "Chợ Cần Thơ", "Đại học Cần Thơ"],
          "Huế": ["Đại Nội Huế", "Chợ Đông Ba", "Ga Huế", "Bệnh viện Trung ương Huế"]}
MODES = {"motorbike": ["đi xe máy", "chạy xe máy"], "car": ["đi ô tô", "lái xe hơi"], "walk": ["đi bộ"], "transit": ["đi xe buýt"]}


@template("maps", 0.9)
def h3_leave_by(ctx: Ctx):
    """'Phải có mặt ở X lúc H, nhắc tôi đi sao cho tới sớm N phút': route time read, reminder at H - N - duration."""
    home = ctx.profile.get("home_address")
    if not home:
        raise Skip("no home address")
    ctx.require("maps", "reminders")
    places = [p for p in PLACES.get(ctx.profile.get("city") or "", []) if fold(p) not in fold(home)]
    if not places:
        raise Skip("no place for this city")
    place = ctx.rng.choice(places)
    mode = ctx.pick(None, "motorbike", "motorbike", "car", "walk")
    early = ctx.pick(0, 10, 15, 20, 30)
    day = ctx.now + timedelta(days=ctx.pick(0, 1, 1))
    arrive = clock(day, ctx.rng.randint(7, 20), ctx.pick(0, 0, 30))
    if arrive <= ctx.now + timedelta(hours=2):
        arrive += timedelta(days=1)
    how = f" {ctx.rng.choice(MODES[mode])}" if mode else ""
    tail = f"sao cho tới sớm {say_minutes(early, ctx)}" if early else "cho kịp giờ"
    ctx.say(ctx.pick(f"{when(ctx, arrive)} {ctx.voice.me()} phải có mặt ở {place}, xem{how} từ nhà qua đó mất bao lâu rồi nhắc {ctx.voice.me()} ra khỏi nhà {tail}",
                     f"{ctx.voice.me()} hẹn ở {place} lúc {when(ctx, arrive)}, tính đường{how} từ nhà rồi nhắc {ctx.voice.me()} xuất phát {tail}"))
    res = ctx.call("maps.get_route", origin=home, destination=place, mode=mode)
    minutes = (res.get("route") or {}).get("duration_min")
    if not minutes or (mode == "walk" and minutes > 45):
        raise Skip("no route, or too far to walk")
    leave = arrive - timedelta(minutes=minutes + early)
    if leave <= ctx.now:
        raise Skip("leave time in the past")
    ctx.call("reminders.create", content=f"Rời nhà đi {place}", time=ctx.iso(leave))


@template("appliances", 1.0)
def h3_appliance_delay(ctx: Ctx):
    """Start a cycle at a said clock time or after a said wait (delay_minutes counted from now), or right away."""
    st = own(ctx, "appliances")
    items = unique_names([a for a in st.get("appliances") or [] if a.get("cycles") and a.get("cycle_labels")])
    if not items:
        raise Skip("no appliance")
    for a in st["appliances"]:
        _idle(a)
    a = ctx.rng.choice(items)
    code = ctx.rng.choice([c for c in a["cycles"] if c in a["cycle_labels"]])
    label = a["cycle_labels"][code]
    mode = ctx.rng.choices(["at", "in", "now"], [5, 3, 2])[0]
    run = ctx.pick(f"chế độ {label}", label)
    if mode == "at":
        target = ctx.now + timedelta(minutes=ctx.rng.randint(45, 600))
        target = target.replace(minute=target.minute // 15 * 15, second=0, microsecond=0)
        if not 6 <= target.hour <= 23 or target <= ctx.now + timedelta(minutes=30):
            raise Skip("odd hour")
        delay = int((target - ctx.now).total_seconds() // 60)
        ctx.say(ctx.pick(f"hẹn {a['name']} chạy {run} lúc {when(ctx, target)}", f"{when(ctx, target)} cho {a['name']} chạy {run}",
                         f"cài {a['name']} {run}, tới {when(ctx, target)} mới bắt đầu"))
        ctx.call("appliances.list")
        ctx.call("appliances.start_cycle", appliance_id=a["id"], cycle=code, delay_minutes=delay)
    elif mode == "in":
        delay = ctx.rng.choice([30, 45, 60, 90, 120, 180])
        ctx.say(ctx.pick(f"{say_minutes(delay, ctx)} nữa thì cho {a['name']} chạy {run}", f"hẹn {a['name']} {run}, {say_minutes(delay, ctx)} nữa mới chạy"))
        ctx.call("appliances.list")
        ctx.call("appliances.start_cycle", appliance_id=a["id"], cycle=code, delay_minutes=delay)
    else:
        ctx.say(ctx.pick(f"cho {a['name']} chạy {run} luôn bây giờ", f"bật {a['name']} {run} ngay đi"))
        ctx.call("appliances.list")
        ctx.call("appliances.start_cycle", appliance_id=a["id"], cycle=code)


COURSE_WORDS = {"Nhiếp ảnh điện thoại": ["nhiếp ảnh", "chụp ảnh điện thoại"], "Tiếng Hàn sơ cấp 1": ["tiếng Hàn"],
                "Excel văn phòng nâng cao": ["Excel"], "Tiếng Anh giao tiếp cơ bản": ["tiếng Anh giao tiếp"],
                "Lập trình Python cho người mới": ["Python", "lập trình Python"], "Tiếng Nhật N5": ["tiếng Nhật"], "IELTS 6.5 cấp tốc": ["IELTS"]}


@template("learning", 1.0)
def h3_learning_minutes(ctx: Ctx):
    """Log study minutes said as a span ('từ 7 rưỡi tới 8 giờ 10'), up to now, with a correction, or for two courses."""
    st = own(ctx, "learning")
    courses = [c for c in st.get("courses") or [] if c.get("name") in COURSE_WORDS]
    if len(courses) < 2:
        raise Skip("too few known courses")
    for c in courses:
        c["enrolled"] = True
    me = ctx.voice.me()
    mode = ctx.rng.choices(["span", "until_now", "correction", "two"], [3, 3, 2, 2])[0]
    c = ctx.rng.choice(courses)
    word = ctx.rng.choice(COURSE_WORDS[c["name"]])
    if mode == "two":
        c2 = ctx.rng.choice([x for x in courses if x is not c])
        w2 = ctx.rng.choice(COURSE_WORDS[c2["name"]])
        m1, m2 = ctx.rng.choice([20, 25, 30, 40, 45, 60]), ctx.rng.choice([15, 20, 30, 35, 50, 90])
        ctx.say(ctx.pick(f"hôm nay {me} học {word} {say_minutes(m1, ctx)}, {w2} {say_minutes(m2, ctx)}, ghi vô từng khoá",
                         f"ghi giùm: {word} {say_minutes(m1, ctx)}, còn {w2} {say_minutes(m2, ctx)}"))
        ctx.call("learning.list_courses")
        ctx.call("learning.log_progress", course_id=c["id"], minutes=m1)
        ctx.call("learning.log_progress", course_id=c2["id"], minutes=m2)
        return
    end = ctx.now.replace(second=0, microsecond=0)
    if mode == "span":
        end = end - timedelta(minutes=ctx.rng.choice([0, 30, 60, 120]))
        end = end.replace(minute=end.minute // 5 * 5)
    minutes = ctx.rng.choice([20, 25, 35, 40, 45, 50, 55, 70, 80, 95])
    start = end - timedelta(minutes=minutes)
    if mode != "span":
        start = start.replace(minute=start.minute // 5 * 5)
        minutes = int((end - start).total_seconds() // 60)
    if start.date() != ctx.now.date() or minutes <= 0:
        raise Skip("crosses midnight")
    s_say = say_time(start.hour, start.minute, ctx.rng)
    if mode == "span":
        ctx.say(ctx.pick(f"{me} học {word} từ {s_say} tới {say_time(end.hour, end.minute, ctx.rng)}, ghi vô giùm",
                         f"ghi tiến độ khoá {word}, {me} học từ {s_say} đến {say_time(end.hour, end.minute, ctx.rng)}"))
    elif mode == "until_now":
        ctx.say(ctx.pick(f"{me} học {word} từ {s_say} tới giờ, ghi vô {ctx.voice.please()}", f"ghi số phút học {word}, từ {s_say} đến bây giờ"))
    else:
        wrong = start - timedelta(minutes=ctx.rng.choice([15, 30, 60]))
        ctx.say(f"{me} học {word} từ {say_time(wrong.hour, wrong.minute, ctx.rng)}, {ctx.pick('à không', 'à nhầm')}, {s_say} tới giờ, ghi giùm")
    ctx.call("learning.list_courses")
    ctx.call("learning.log_progress", course_id=c["id"], minutes=minutes)


# -- E. two parts, both done -----------------------------------------------------------------------------------------
@template("contacts", 0.8)
def h3_two_recipients(ctx: Ctx):
    """The same message to two people: two sends (one search each by SMS, one chat list on Zalo)."""
    msg = ctx.rng.choice(SMS_TEXTS)
    if ctx.installed("chat_ott") and ctx.chance(0.5):
        ctx.require("chat_ott")
        chats = unique_names([c for c in (ctx.get("chat_ott") or {}).get("chats") or [] if c.get("type") == "direct"])
        if len(chats) < 2:
            raise Skip("too few chats")
        a, b = ctx.rng.sample(chats, 2)
        ctx.say(ctx.pick(f"nhắn Zalo cho {spoken_name(a['name'])} với {spoken_name(b['name'])} là {msg}",
                         f"Zalo báo {spoken_name(a['name'])} và {spoken_name(b['name'])} là {msg}"))
        ctx.call("chat_ott.list_chats")
        ctx.call("chat_ott.send_message", chat_id=a["id"], content=msg)
        ctx.call("chat_ott.send_message", chat_id=b["id"], content=msg)
        return
    ctx.require("contacts", "sms")
    p1, n1 = contact(ctx)
    p2, n2 = contact(ctx)
    if p1["id"] == p2["id"]:
        raise Skip("same contact")
    ctx.say(ctx.pick(f"nhắn tin cho {spoken_name(n1)} với {spoken_name(n2)} là {msg}", f"gửi tin nhắn cho cả {spoken_name(n1)} và {spoken_name(n2)}: {msg}"))
    for p, n in ((p1, n1), (p2, n2)):
        ctx.call("contacts.search", query=p["name"] if fold(n) == fold(p["name"]) else n)
        ctx.call("sms.send", contact_id=p["id"], content=msg)


