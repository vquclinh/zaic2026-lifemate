"""Round-25 scenario templates (`--set real`) for the 11 public-test apps, written to the shape of real requests.

The round-2 templates of these apps (public_apps.py) say one thing about one app in about 13 words. The real requests
that use these apps are different (text EDA of round 25, scripts/text_eda.py): about 23 words, half of them go on to a
second app (calendar, reminders, messages, a ride, a route, notes, tasks, the shopping list), they carry a reason, refer
back to what was just said or to an earlier turn ("hôm đó", "chuyến đó"), sometimes correct themselves, and rarely ask.

A request here is a main part about a public app and, for about half of them, one or two follow-up parts on the apps
train uses. A part is written first (its apps installed, its values drawn, its clause said) and run afterwards, so
the gold calls come in the order the request is said and every ID comes from a tool result. A follow-up reads what
the main part is about (when, where, what) and speaks of it with a reference word. Some main parts move their search
into an earlier turn written with the request (Ctx.past): the request then only names the item of that turn.

States follow the docstrings of the apps' simulator code (the copy kept in `public_tools`), never the public test
states or labels; every name and sentence below is invented. Labels of the train apps follow the conventions counted
in train. Only aggregates of the public requests shaped the set: their length and markers (the transcripts), and which
apps the system's own answers go on to and how often (the template and follow-up weights).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from . import Ctx, Skip, template, used_apps
from .common import at, contact, make_ids, messenger, spoken_name
from .public_apps import (
    CITY_PAIRS,
    LANGS,
    _city,
    _grocery_pick,
    _product,
    ecommerce_state,
    grocery_state,
    habits_state,
    pantry_state,
    recipes_state,
    tickets_state,
    transit_state,
)
from .vi import (
    QUESTION_CLOSE,
    REPAIRS,
    is_question,
    iso,
    say_day,
    say_int,
    say_money,
    say_time,
)

REAL = "r25_"  # name prefix of these templates (make_scenarios.py --set real)


@dataclass
class Part:
    text: str                                # the clause as said: lower case, no closing mark
    run: Callable[[], None]                  # its gold calls
    when: datetime | None = None             # the moment it is about (a show, a departure, a parking start)
    where: str | None = None                 # the place, as a route or a ride takes it
    what: str = ""                           # a short name for titles and reminders ("xem kịch Mùa lá rụng")
    done: str = ""                           # what to tell someone about it ("đã có vé xem kịch rồi")
    lead: tuple = ()                         # reasons a speaker may give first
    items: list = field(default_factory=list)  # (name, quantity) things still to buy
    out: dict = field(default_factory=dict)  # filled when the part runs (a translation, for a follow-up to use)
    refs: tuple = ("đó",)                    # how a follow-up points back at its time: "giờ đó", "hôm diễn"
    place: tuple = ("chỗ đó",)               # how a follow-up points back at its place: "chỗ đó", "nhà hát"
    kind: str = ""                           # "translate": follow-ups pass the translation on
    free: bool = False                       # a follow-up that does not lean on the main part: may be said first


# -- wording ------------------------------------------------------------------------------------------------------
def me(ctx: Ctx) -> str:
    return ctx.voice.me()


def fix(ctx: Ctx, real: str, decoys, p: float = 0.24) -> str:
    """`real`, or for a share of the requests a wrong value said first and corrected (one correction a request)."""
    decoys = [d for d in decoys if d != real]
    if getattr(ctx, "_fixed", False) or not decoys or not ctx.chance(p):
        return real
    ctx._fixed = True
    return ctx.rng.choice(decoys) + ctx.rng.choice(REPAIRS) + real


def count(ctx: Ctx, n: int, words: float = 0.8) -> str:
    return say_int(n, ctx.rng, words)


def clock(ctx: Ctx, dt: datetime) -> str:
    return say_time(dt.hour, dt.minute, ctx.rng)


def day_of(ctx: Ctx, dt: datetime) -> str:
    return say_day(ctx.now, dt, ctx.rng)


def span(ctx: Ctx, minutes: int) -> str:
    if minutes == 30:
        return ctx.pick("nửa tiếng", "ba mươi phút", "30 phút")
    if minutes == 90:
        return ctx.pick("một tiếng rưỡi", "tiếng rưỡi")
    if minutes % 60 == 0:
        return f"{count(ctx, minutes // 60)} tiếng"
    return f"{count(ctx, minutes, 0.5)} phút"


def mix(ctx: Ctx, whys, asks, bare: float = 0.25) -> str:
    """A command with the reason people give for it, in the orders they say the two ("hết tiền rồi, nạp thẻ đi", "nạp thẻ
    đi, hết tiền rồi", "hết tiền rồi nên nạp thẻ đi"), or the command alone for a share `bare`."""
    ask = ctx.rng.choice(asks)
    if not whys or ctx.chance(bare):
        return ask
    why = ctx.rng.choice(whys)
    return ctx.pick(f"{why}, {ask}", f"{why}, {ask}", f"{ask}, {why}", f"{why} nên {ask}", f"{ask} vì {why}", f"{why} rồi đó, {ask}")


def title(text: str) -> str:
    return text[:1].upper() + text[1:]


def home(ctx: Ctx) -> tuple[str, str]:
    """(said, address) of where the speaker starts from: home or work, from the profile."""
    options = [(s, ctx.profile.get(k)) for s, k in (("nhà", "home_address"), ("công ty", "work_address")) if ctx.profile.get(k)]
    if not options:
        raise Skip("no address in the profile")
    return ctx.rng.choice(options)


def need(ctx: Ctx, *apps: str) -> None:
    """Ctx.require for a follow-up, but not an app the history already used: its IDs are then on the page, and train
    writes from them without reading again."""
    used = used_apps(ctx.sample_history_only())
    if any(app in used for app in apps):
        raise Skip("the history uses the app")
    ctx.require(*apps)


PARTICLES = {"north": ["", "", " nhé", " nhé", " nha", " với"], "central": ["", "", " nghe", " hỉ", " nghe em", " nha"],
             "south": ["", "", " nha", " nghen", " nha em", " nghe"]}
ENDS = ("nhé", "nha", "nghe", "nghen", "hỉ", "với", "luôn", "giùm", "dùm", "thôi", "đi", "nữa", "cái", "liền", "khỏi", "đó", "rồi")
NOT_ASKED = (" thì ", " giùm", " giúp", " dùm", " hộ ", "nhắc ", "báo ", "xem ", "coi ", "mở ", "kiểm tra")


def speak(ctx: Ctx, core: str) -> None:
    """Sets the request text: an opening of the speaker's region, the clauses, and a closing particle only where the
    last clause does not already end in one (Voice.wrap closes every request, which reads wrong after several clauses).
    Disfluencies are those of Voice (make_scenarios.py --disfluent)."""
    v = ctx.voice
    openings = v.style["open"]
    if v.me_word == "em":
        openings = [o for o in openings if not o.startswith(("Em ", "Con ", "Bé "))]
    if v.me_word != "cô":
        openings = [o for o in openings if not o.startswith("Con ")]
    openings = [o for o in openings if not o.startswith(("Ừm", "Ê ", "Ơ "))]  # rare in the real requests of these apps
    opening = ctx.rng.choice(openings + [""] * len(openings))
    core = core.strip().rstrip(".!?")
    last = re.split(r"[,.:]\s", core)[-1]
    question = is_question(last) and not any(w in f" {last}" for w in NOT_ASKED)
    if question:
        closing = ctx.rng.choice(QUESTION_CLOSE[v.region])
    else:
        closing = "" if last.split()[-1].lower() in ENDS else ctx.rng.choice(PARTICLES[v.region])
    v.marks = []
    if v.disfluent and v.drng.random() < v.disfluent:
        opening, core = v._disfluency(opening, core)
    text = opening + core + closing
    text = text[:1].upper() + text[1:]
    ctx.text = text + (ctx.rng.choice(["?", "?", ""]) if question else ctx.rng.choice([".", ".", "", "!"]))


def chore(ctx: Ctx) -> str:
    """An everyday thing to be reminded of, not said twice in one request."""
    used = ctx.__dict__.setdefault("_chores", set())
    c = ctx.rng.choice([x for x in CHORES if x not in used])
    used.add(c)
    return c


def join(ctx: Ctx, parts: list[Part]) -> str:
    """The clauses in order, tied the way people tie them when they ask for several things in one breath."""
    text = parts[0].text
    for k, p in enumerate(parts[1:]):
        last = k == len(parts) - 2 and len(parts) > 2
        link = ctx.pick(", rồi ", ", cuối cùng ", ". Xong hết thì ", ", với lại ", " rồi ", " và ", ". À mà ") if last else \
            ctx.pick(", rồi ", " rồi ", " rồi ", ", xong ", " sau đó ", ". Xong ", ". Rồi ", " với ", ", tiện thể ", " đồng thời ", " và ",
                     ". À, ", ", còn nữa, ", ", nhân tiện ", ". Tiện ")
        clause = p.text
        if link == ". À, " or link == ". À mà ":
            clause = clause + ctx.pick(" luôn", " nữa", "")
        text += link + clause
    lead = parts[0].lead
    if lead and ctx.chance(0.5):
        why = ctx.rng.choice(lead)
        text = why + (". " + text[:1].upper() + text[1:] if ctx.chance(0.3) else ctx.pick(", ", ", ", ", nên ") + text)
    return text


# -- follow-ups on the apps train uses --------------------------------------------------------------------------
CHORES = ["gọi thợ sửa máy giặt", "đóng tiền điện", "lấy đồ ở tiệm giặt", "tưới cây ngoài ban công", "đổ xăng xe", "mang áo đi sửa",
          "nộp hồ sơ bảo hiểm", "đón bé ở lớp vẽ", "gia hạn thẻ thư viện", "mua quà sinh nhật cho mẹ", "gửi báo cáo tuần",
          "thay nước bể cá", "đặt bàn ăn tối", "rút tiền mặt", "in vé máy bay", "gọi lại cho chủ nhà", "dọn tủ lạnh",
          "kiểm tra hạn hộ chiếu", "trả sách cho thư viện", "lấy thuốc ở hiệu thuốc"]


def f_calendar(ctx: Ctx, p: Part) -> Part:
    if p.when is None:
        raise Skip("nothing to schedule")
    need(ctx, "calendar")
    ref = ctx.rng.choice(p.refs)
    args = {"title": title(p.what), "start": iso(p.when)}
    if ctx.chance(0.55):
        hours = ctx.rng.choice([1, 2, 2, 3])
        args["end"] = iso(p.when + timedelta(hours=hours))
        text = ctx.pick(f"thêm vào lịch hôm {ref} luôn, chắc mất {count(ctx, hours)} tiếng",
                        f"ghi vô lịch giùm, tính từ giờ {ref} là {count(ctx, hours)} tiếng",
                        f"tạo lịch cho việc này vào giờ {ref}, kéo dài {count(ctx, hours)} tiếng")
    else:
        args["end"] = iso(p.when + timedelta(hours=1))
        text = ctx.pick(f"thêm vào lịch hôm {ref} luôn", f"ghi lên lịch đúng giờ {ref} cho {me(ctx)}", f"nhớ tạo lịch vào giờ {ref}",
                        f"cho vào lịch của {me(ctx)} luôn, đúng giờ {ref}", f"tạo sự kiện trên lịch cho buổi {ref}", f"chặn lịch của {me(ctx)} giờ {ref}",
                        f"lên lịch cái này giùm, giờ thì theo giờ {ref}")
    return Part(text, lambda: ctx.call("calendar.create_event", **args))


def f_reminder(ctx: Ctx, p: Part) -> Part:
    need(ctx, "reminders")
    if p.when is not None and ctx.chance(0.75):
        before = ctx.rng.choice([15, 20, 30, 30, 45, 60, 90, 120])
        t = p.when - timedelta(minutes=before)
        if t <= ctx.now:
            raise Skip("reminder in the past")
        doing = ctx.pick("chuẩn bị đi", "ra khỏi nhà", "xuất phát", "đi cho kịp")
        ref = ctx.rng.choice(p.refs)
        text = ctx.pick(f"nhắc {me(ctx)} trước giờ {ref} {span(ctx, before)} để {doing}",
                        f"trước giờ {ref} {span(ctx, before)} thì nhắc {me(ctx)} {doing}",
                        f"đặt lời nhắc {doing}, sớm hơn giờ {ref} {span(ctx, before)}")
        return Part(text, lambda: ctx.call("reminders.create", content=doing, time=iso(t)))
    job = chore(ctx)
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1, 2]))
    t = at(ctx, day, ctx.rng.choice([7, 8, 9, 12, 17, 18, 19, 20, 21]), ctx.rng.choice([0, 0, 15, 30, 45]))
    if t <= ctx.now:
        t += timedelta(days=1)
    when = f"{clock(ctx, t)} {day_of(ctx, t)}"
    text = ctx.pick(f"nhắc {me(ctx)} {when} {job}", f"{when} nhắc {me(ctx)} {job}", f"đặt nhắc {job} lúc {when}")
    return Part(text, lambda: ctx.call("reminders.create", content=job, time=iso(t)), free=True)


def f_alarm(ctx: Ctx, p: Part) -> Part:
    if p.when is None:
        raise Skip("no time")
    need(ctx, "alarm")
    before = ctx.rng.choice([60, 90, 120, 180])
    t = p.when - timedelta(minutes=before)
    if t <= ctx.now:
        raise Skip("alarm in the past")
    ref = ctx.rng.choice(p.refs)
    text = ctx.pick(f"đặt báo thức sớm hơn giờ {ref} {span(ctx, before)}", f"hẹn báo thức trước giờ {ref} {span(ctx, before)} cho {me(ctx)}",
                    f"báo thức {me(ctx)} dậy trước giờ {ref} {span(ctx, before)}")
    return Part(text, lambda: ctx.call("alarm.create", time=iso(t)))


def f_message(ctx: Ctx, p: Part) -> Part:
    if not p.done and p.kind != "translate":
        raise Skip("nothing to tell")
    channels = ["chat_ott", "sms"] if ctx.chance(0.65) else ["sms", "chat_ott"]
    used = used_apps(ctx.sample_history_only())
    channels = [c for c in channels if c not in used and not (c == "sms" and "contacts" in used)]
    if not channels:
        raise Skip("the history uses the app")
    try:
        who, send, verb = messenger(ctx, channels[0])
    except Skip:
        if len(channels) < 2:
            raise
        who, send, verb = messenger(ctx, channels[1])
    if p.kind == "translate":
        text = ctx.pick(f"{verb} {who} nguyên câu dịch {ctx.rng.choice(p.refs)}", f"gửi bản dịch {ctx.rng.choice(p.refs)} cho {who}",
                        f"{verb} {who} câu vừa dịch")
        return Part(text, lambda: send(p.out["translation"]))
    text = ctx.pick(f"{verb} {who} là {p.done}", f"{verb} {who} báo {p.done}", f"báo cho {who} biết {p.done}",
                    f"{verb} {who} một câu là {p.done}", f"{verb} {who}, nội dung là {p.done}", f"cho {who} hay là {p.done}, {verb.split(' cho')[0]} giùm")
    return Part(text, lambda: send(title(p.done)))


def f_call(ctx: Ctx, p: Part) -> Part:
    need(ctx, "contacts", "phone")
    person, name = contact(ctx)

    def run():
        ctx.call("contacts.search", query=name)
        ctx.call("phone.call", contact_id=person["id"])
    who = spoken_name(name)
    return Part(ctx.pick(f"gọi cho {who} luôn", f"bấm gọi {who} giùm {me(ctx)}", f"nối máy cho {me(ctx)} gặp {who}"), run)


def f_note(ctx: Ctx, p: Part) -> Part:
    if not p.what:
        raise Skip("nothing to note")
    need(ctx, "notes")
    name = ctx.pick("Việc cần nhớ", "Kế hoạch tuần", "Ghi nhanh", "Chuyện trong nhà", "Sổ tay", "Lịch trình")
    if p.kind == "translate":
        text = ctx.pick(f"lưu bản dịch vào ghi chú tên {name}", f"chép câu dịch {ctx.rng.choice(p.refs)} vào ghi chú {name}")
        return Part(text, lambda: ctx.call("notes.create", title=name, content=p.out["translation"]))
    body = title(p.done or p.what)
    text = ctx.pick(f"ghi chú lại là {p.done or p.what}, đặt tên ghi chú là {name}", f"tạo ghi chú {name}, ghi {p.done or p.what}",
                    f"viết vào ghi chú mới tên {name}: {p.done or p.what}", f"mở một ghi chú tiêu đề {name}, nội dung {p.done or p.what}",
                    f"lưu lại thành ghi chú {name} là {p.done or p.what}")
    return Part(text, lambda: ctx.call("notes.create", title=name, content=body))


def f_task(ctx: Ctx, p: Part) -> Part:
    need(ctx, "tasks")
    if p.when is not None and ctx.chance(0.6):
        due = at(ctx, p.when - timedelta(days=1), ctx.rng.choice([17, 18, 20, 21]))
        if due <= ctx.now:
            raise Skip("task in the past")
        job = ctx.pick("chuẩn bị đồ", "sạc pin máy ảnh", "in giấy tờ", "xếp vali", "kiểm tra giấy tờ")
        text = ctx.pick(f"thêm việc {job}, hạn {clock(ctx, due)} hôm trước {ctx.rng.choice(p.refs)}",
                        f"tạo việc cần làm {job} trước {ctx.rng.choice(p.refs)} một hôm, hạn {clock(ctx, due)}")
        return Part(text, lambda: ctx.call("tasks.add", title=title(job), due=iso(due)))
    job = chore(ctx)
    due = at(ctx, ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3])), ctx.rng.choice([9, 12, 17, 20]))
    text = ctx.pick(f"thêm việc {job} vào danh sách việc, hạn {clock(ctx, due)} {day_of(ctx, due)}",
                    f"ghi thêm việc {job}, {day_of(ctx, due)} {clock(ctx, due)} phải xong")
    return Part(text, lambda: ctx.call("tasks.add", title=title(job), due=iso(due)), free=True)


def f_ride(ctx: Ctx, p: Part) -> Part:
    if p.where is None or p.when is None:
        raise Skip("nowhere to go")
    need(ctx, "ride_hailing")
    said, address = home(ctx)
    vehicle, v_said = ctx.rng.choice([("car4", "xe bốn chỗ"), ("car4", "ô tô 4 chỗ"), ("car7", "xe bảy chỗ"), ("bike", "xe máy"),
                                      ("bike", "xe ôm"), ("car7", "xe 7 chỗ")])
    before = ctx.rng.choice([30, 45, 60, 90])
    t = p.when - timedelta(minutes=before)
    if t <= ctx.now:
        raise Skip("ride in the past")
    ref, place = ctx.rng.choice(p.refs), ctx.rng.choice(p.place)
    text = ctx.pick(f"đặt {v_said} từ {said} tới {place}, đón {me(ctx)} trước giờ {ref} {span(ctx, before)}",
                    f"gọi sẵn {v_said} đón ở {said} lúc {clock(ctx, t)} hôm {ref} để qua {place}",
                    f"đặt luôn {v_said} chở {me(ctx)} từ {said} qua {place}, đón sớm hơn giờ {ref} {span(ctx, before)}",
                    f"hẹn trước một chuyến {v_said} từ {said} ra {place}, {clock(ctx, t)} hôm {ref} đón",
                    f"đặt trước {v_said} đưa {me(ctx)} từ {said} đến {place}, có mặt ở {said} trước giờ {ref} {span(ctx, before)}")
    return Part(text, lambda: ctx.call("ride_hailing.book", pickup=address, dropoff=p.where, vehicle=vehicle, schedule_time=iso(t)))


def f_route(ctx: Ctx, p: Part) -> Part:
    if p.where is None:
        raise Skip("nowhere to go")
    need(ctx, "maps")
    said, address = home(ctx)
    place = ctx.rng.choice(p.place)
    mode, m_said = ctx.rng.choice([(None, ""), (None, ""), ("car", " bằng ô tô"), ("walk", " nếu đi bộ"), ("transit", " bằng xe buýt")])
    text = ctx.pick(f"xem đường từ {said} tới {place}{m_said} đi bao lâu", f"chỉ đường{m_said} từ {said} qua {place} giùm",
                    f"coi từ {said} ra {place}{m_said} mất bao lâu", f"tìm lộ trình{m_said} từ {said} đến {place}", f"từ {said} đi {place}{m_said} thì đi đường nào")
    return Part(text, lambda: ctx.call("maps.get_route", origin=address, destination=p.where, mode=mode))


def f_shopping(ctx: Ctx, p: Part) -> Part:
    need(ctx, "shopping_list")
    if p.items:  # (name, quantity or None, unit): a quantity is passed only when it is said
        names = ctx.rng.sample(p.items, min(len(p.items), ctx.rng.choice([1, 2, 2])))
        said = " với ".join(f"{count(ctx, q)} {u} {n}" if q else n for n, q, u in names)
        text = ctx.pick(f"thêm {said} vào danh sách đi chợ", f"ghi {said} vô danh sách mua sắm", f"cho {said} vào danh sách cần mua",
                        f"{said} thì bỏ vô danh sách đi chợ")

        def run():
            for n, q, _ in names:
                ctx.call("shopping_list.add", name=n, quantity=q)
        return Part(text, run)
    thing, q = ctx.rng.choice([("giấy ăn", 2), ("nước rửa bát", 1), ("pin tiểu", 4), ("túi rác", 3), ("bột giặt", 1), ("khăn lau bếp", 2),
                               ("nến thơm", 1), ("băng dính", 2)])
    text = ctx.pick(f"thêm {count(ctx, q)} {thing} vào danh sách đi chợ nữa", f"ghi thêm {count(ctx, q)} {thing} vô danh sách mua sắm")
    return Part(text, lambda: ctx.call("shopping_list.add", name=thing, quantity=q), free=True)


def f_weather(ctx: Ctx, p: Part) -> Part:
    """The forecast of the day the main part is about (train passes the date alone: the city is the user's own)."""
    if p.when is None or (p.when.date() - ctx.now.date()).days > 6:
        raise Skip("no day to look up")
    need(ctx, "weather")
    ref = ctx.rng.choice([r for r in p.refs if r in ("đó", "ấy")] or ["đó"])
    text = ctx.pick(f"xem thời tiết hôm {ref} thế nào", f"coi hôm {ref} trời có mưa không", f"kiểm tra dự báo thời tiết ngày {ref} giùm {me(ctx)}")
    return Part(text, lambda: ctx.call("weather.get_forecast", date=p.when.strftime("%Y-%m-%d")))


SUBJECTS = ["Thông báo", "Lời nhắn cho khách", "Bản dịch", "Thông tin cần biết", "Nhắn khách thuê", "Gửi đối tác"]


def f_email(ctx: Ctx, p: Part) -> Part:
    """A draft that carries the translation to a contact who has an e-mail address."""
    if p.kind != "translate":
        raise Skip("nothing to mail")
    need(ctx, "email")
    if "contacts" in used_apps(ctx.sample_history_only()):
        raise Skip("the history uses the app")
    if not ctx.installed("contacts"):  # few contact books carry addresses: take one that does
        books = [b for b in ctx.pool.get("contacts") or [] if any(c.get("email") for c in b.get("contacts") or [])]
        if not books:
            raise Skip("no contact with an e-mail address")
        ctx.install("contacts", ctx.rng.choice(books))
    for _ in range(8):
        person, name = contact(ctx)
        if person.get("email"):
            break
    else:
        raise Skip("no contact with an e-mail address")
    subject, who = ctx.rng.choice(SUBJECTS), spoken_name(name)
    text = ctx.pick(f"soạn nháp email gửi {who}, tiêu đề {subject}, nội dung là câu dịch {ctx.rng.choice(p.refs)}",
                    f"tạo thư nháp cho {who} với tiêu đề {subject}, chép bản dịch vào phần nội dung",
                    f"viết sẵn email nháp gửi {who}, tiêu đề là {subject}, nội dung để nguyên câu vừa dịch")

    def run():
        ctx.call("contacts.search", query=name)
        ctx.call("email.create_draft", to=[person["email"]], subject=subject, body=p.out["translation"])
    return Part(text, run)


LOT_NAMES = ["Bãi xe cổng chính", "Hầm xe số 1", "Bãi đỗ phía sau", "Bãi gửi xe đường bên", "Bãi xe 24 giờ", "Hầm gửi xe tầng B1"]


def f_park(ctx: Ctx, p: Part) -> Part:
    """A place to leave the car near where the main part happens: looked up, or looked up and reserved."""
    if p.where is None or p.when is None or ctx.installed("parking"):
        raise Skip("nowhere to park")
    names = ctx.rng.sample(LOT_NAMES, ctx.rng.choice([2, 3]))
    prices = ctx.rng.sample([10000, 15000, 20000, 25000, 30000, 40000], len(names))
    lots = [{"id": i, "name": n, "address": f"{ctx.rng.randint(1, 150)} đường {ctx.rng.choice(['Trần Phú', 'Lê Lợi', 'Hai Bà Trưng', 'Nguyễn Trãi'])}",
             "area": p.where, "price_per_hour": c, "available_spots": ctx.rng.choice([2, 5, 12, 30])}
            for i, n, c in zip(make_ids(ctx, ["lot", "pk", "p", "bai"], len(names)), names, prices)]
    ctx.install("parking", {"lots": lots, "sessions": []})
    place, ref = ctx.rng.choice(p.place), ctx.rng.choice(p.refs)
    if ctx.chance(0.4):
        text = ctx.pick(f"coi gần {place} có bãi gửi xe nào không", f"tìm giúp chỗ đỗ xe quanh {place}", f"xem quanh {place} gửi xe ở đâu được")
        return Part(text, lambda: ctx.call("parking.find", near=p.where))
    lot = min(lots, key=lambda x: x["price_per_hour"])
    before, hours = ctx.rng.choice([30, 30, 60]), ctx.rng.choice([2, 3, 4, 5, 6])
    start = p.when - timedelta(minutes=before)
    if start <= ctx.now:
        raise Skip("parking in the past")
    text = ctx.pick(f"giữ luôn một chỗ ở bãi rẻ nhất gần {place}, gửi từ {clock(ctx, start)} hôm {ref}, {count(ctx, hours)} tiếng",
                    f"tìm bãi gửi xe rẻ nhất quanh {place} rồi đặt chỗ {count(ctx, hours)} tiếng, bắt đầu trước giờ {ref} {span(ctx, before)}")

    def run():
        ctx.call("parking.find", near=p.where)
        ctx.call("parking.reserve", lot_id=lot["id"], from_time=iso(start), hours=hours)
    return Part(text, run)


def f_grocery(ctx: Ctx, p: Part) -> Part:
    if ctx.installed("grocery"):
        raise Skip("grocery is the main part")
    part = grocery_part(ctx)
    part.lead, part.free = (), True
    return part


def f_pantry(ctx: Ctx, p: Part) -> Part:
    """A look at what the kitchen still has, next to cooking or ordering."""
    if ctx.installed("pantry"):
        raise Skip("pantry is the main part")
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    k = ctx.rng.randrange(len(picks))
    said = ctx.rng.choice(picks[k][2])
    text = ctx.pick(f"coi tủ bếp nhà {me(ctx)} còn {said} không", "kiểm tra trong bếp còn những gì", f"xem tủ bếp còn bao nhiêu {said}",
                    f"mở tủ bếp ra coi còn {said} không")
    return Part(text, lambda: ctx.call("pantry.list_items"), free=True)


FOLLOW = {"calendar": f_calendar, "reminder": f_reminder, "alarm": f_alarm, "message": f_message, "call": f_call, "note": f_note,
          "task": f_task, "ride": f_ride, "route": f_route, "shopping": f_shopping, "weather": f_weather, "email": f_email,
          "park": f_park, "grocery": f_grocery, "pantry": f_pantry}
MORE = 1.02   # scales the share of requests that go on to a follow-up
SECOND = 0.25  # share of those that go on to a second one


def compose(ctx: Ctx, main: Part, follow: dict[str, float], more: float = 0.5) -> None:
    """Says and runs `main`, with one follow-up for a share `more` (times MORE) of the requests and a second one for a
    share SECOND of those. `follow` gives the follow-ups that fit this main part and their weights, which follow the
    apps the real requests of each public app go on to (calendar and rides after tickets, the shopping list after a
    recipe; reminders, notes and SMS less often than a template writer reaches for them). A follow-up that does not
    lean on the main part is sometimes said first."""
    parts = [main]
    if follow and ctx.chance(min(0.95, more * MORE)):
        rest = dict(follow)
        for _ in range(2 if len(rest) > 1 and ctx.chance(SECOND) else 1):
            part = None
            while rest and part is None:  # a kind that does not fit this request (no time, no contact) gives way to another
                k = ctx.rng.choices(list(rest), list(rest.values()))[0]
                del rest[k]
                try:
                    part = FOLLOW[k](ctx, main)
                except Skip:
                    continue
            if part is None:
                break
            if part.free and ctx.chance(0.25):
                parts.insert(0, part)
            else:
                parts.append(part)
    speak(ctx, join(ctx, parts))
    for p in parts:
        p.run()


# -- event tickets --------------------------------------------------------------------------------------------------
EVENTS = [("Đêm nhạc Gió Mùa", "ca nhạc", "Nhà hát Sông Hồng"), ("Kịch Mùa lá rụng", "kịch", "Sân khấu Hoa Sữa"),
          ("Hòa nhạc Dạ Khúc", "hòa nhạc", "Nhà hát Ánh Dương"), ("Liveshow Về Nhà", "ca nhạc", "Cung thể thao Tây Hồ"),
          ("Triển lãm Sắc Màu Phố", "triển lãm", "Trung tâm nghệ thuật Bến Xưa"), ("Hài kịch Cười Xuyên Việt", "hài", "Rạp Đại Nam"),
          ("Trận Sao Vàng gặp Hải Đăng", "bóng đá", "Sân Lạch Tray"), ("Hội chợ gốm Bát Xanh", "hội chợ", "Công viên Hòa Bình"),
          ("Phim Chuyến tàu cuối", "phim", "Rạp Kim Đồng"), ("Xiếc Vòng Tròn Lửa", "xiếc", "Rạp xiếc Trung tâm"),
          ("Đêm thơ Trăng Rằm", "văn nghệ", "Nhà văn hóa Thanh Niên"), ("Lễ hội ẩm thực Ba Miền", "lễ hội", "Quảng trường Lam Sơn"),
          ("Giải chạy Bình Minh", "thể thao", "Hồ Bán Nguyệt"), ("Workshop làm nến thơm", "workshop", "Tiệm Mộc An"),
          ("Nhạc kịch Cánh Đồng Hoa", "nhạc kịch", "Nhà hát Bến Thành Mới"), ("Đêm jazz Phố Cổ", "ca nhạc", "Phòng trà Lặng")]
EVENT_WHY = ["cuối tuần này nhà {me} có khách", "sinh nhật vợ {me} sắp tới rồi", "lâu rồi cả nhà chưa đi chơi", "mấy đứa bạn rủ đi",
             "{me} hứa dẫn con đi rồi", "công ty cho nghỉ một hôm", "bố mẹ {me} lên chơi", "{me} muốn đổi gió chút", "kỷ niệm ngày cưới của {me} tới nơi rồi",
             "đứa cháu {me} mê cái này lắm", "{me} được thưởng nên muốn khao cả nhóm", "dạo này làm căng quá, {me} muốn xả hơi", "{me} lỡ hứa với bạn gái rồi",
             "nhóm lớp cũ của {me} hẹn gặp nhau"]


def events_real(ctx: Ctx) -> dict:
    picks = ctx.rng.sample(EVENTS, ctx.rng.randint(5, 9))
    events = []
    for i, (n, c, v) in zip(make_ids(ctx, ["ev", "evt", "e", "show"], len(picks)), picks):
        day = ctx.now + timedelta(days=ctx.rng.randint(1, 12))
        events.append({"id": i, "name": n, "category": c, "date": day.strftime("%Y-%m-%d"),
                       "time": ctx.pick("19:30", "20:00", "15:00", "09:00", "18:00", "14:30"), "venue": v,
                       "price": ctx.rng.choice([0, 80000, 150000, 250000, 400000, 650000, 900000]), "available": ctx.rng.choice([4, 10, 50, 200])})
    return {"events": events, "bookings": []}


def event_part(ctx: Ctx) -> Part:
    st = events_real(ctx)
    ctx.install("event_tickets", st)
    e = ctx.rng.choice(st["events"])
    qty = ctx.rng.choice([1, 2, 2, 3, 4, 5])
    if qty > e["available"]:
        raise Skip("sold out")
    hh, mm = map(int, e["time"].split(":"))
    when = datetime.fromisoformat(e["date"]).replace(hour=hh, minute=mm, tzinfo=ctx.now.tzinfo)
    n = fix(ctx, count(ctx, qty), [count(ctx, k) for k in (1, 2, 3, 4)])
    short = e["name"][:1].lower() + e["name"][1:] if e["name"].split()[0] in ("Kịch", "Phim", "Xiếc", "Trận", "Hài", "Hòa", "Đêm", "Triển", "Hội", "Lễ", "Giải", "Nhạc") else e["name"]
    part = Part("", None, when=when, where=e["venue"], what=f"xem {short}", done=f"đã có {count(ctx, qty)} vé {short} rồi",
                lead=tuple(w.format(me=me(ctx)) for w in EVENT_WHY), refs=("đó", "ấy", "diễn"), place=("chỗ đó", "chỗ diễn", "đó"))
    if ctx.chance(0.42):  # the search was an earlier turn; the request names the event it found
        ask = ctx.pick(f"sắp tới có {e['category']} gì hay không em", f"tìm giúp {me(ctx)} mấy sự kiện {e['category']} đang bán vé",
                       f"dạo này có chương trình {e['category']} nào không")
        found = ctx.past(ask, f"Có {e['name']} ở {e['venue']} ngày {when.day}/{when.month} đó ạ.", ("event_tickets.search", {"query": e["category"]}))
        hit = next(x for x in found[0]["events"] if x["name"] == e["name"])
        part.text = ctx.pick(f"ừ, lấy cho {me(ctx)} {n} vé {short} đi", f"ừ được đó, đặt {n} vé cái {short}", f"vậy mua {n} vé {short} luôn",
                             f"ok, {short} đi, {n} vé nha", f"cái {short} nghe được đó, chốt {n} vé", f"ừ thế đặt {short} cho {me(ctx)}, {n} người đi",
                             f"hay đó, {me(ctx)} lấy {n} vé cái ở {e['venue']}")
        part.lead = ()
        part.run = lambda: ctx.call("event_tickets.book", event_id=hit["id"], quantity=qty)
        return part
    part.text = ctx.pick(f"đặt {n} vé {short}", f"mua giúp {me(ctx)} {n} vé {short} ở {e['venue']}", f"lấy {n} vé đi {short}",
                         f"kiếm vé {short}, {me(ctx)} cần {n} vé", f"tìm {short} rồi đặt {n} vé cho {me(ctx)}", f"{short} ở {e['venue']} ấy, giữ {n} vé giùm",
                         f"{me(ctx)} muốn đi {short}, đặt trước {n} vé", f"coi {short} còn vé không rồi lấy {n} vé")

    def run():
        r = ctx.call("event_tickets.search", query=e["name"])
        ctx.call("event_tickets.book", event_id=r["events"][0]["id"], quantity=qty)
    part.run = run
    return part


@template("event_tickets", 3.8)
def r25_event(ctx: Ctx):
    compose(ctx, event_part(ctx), {"calendar": 10, "message": 4, "ride": 4, "weather": 1.5, "park": 1.5, "reminder": 1.5, "alarm": 1, "route": 1, "task": 0.5}, 0.6)


@template("event_tickets", 0.75, "ask")
def r25_event_ask(ctx: Ctx):
    st = events_real(ctx)
    ctx.install("event_tickets", st)
    e = ctx.rng.choice(st["events"])
    short = e["name"]
    speak(ctx, ctx.pick(f"{ctx.rng.choice(EVENT_WHY).format(me=me(ctx))}, đặt vé {short} giúp {me(ctx)}",
                        f"nghe nói {short} hay lắm, mua vé cho cả nhà {me(ctx)} đi", f"lấy vé {short} cho {me(ctx)} với mấy đứa bạn",
                        f"{short} còn vé không, đặt cho nhóm {me(ctx)} luôn", f"đặt giùm vé đi {short}, {me(ctx)} đi cùng mấy người trong công ty"))
    ctx.call("event_tickets.search", query=e["name"])
    ctx.ask("event_tickets.book", "quantity")


# -- train and bus tickets --------------------------------------------------------------------------------------
TRIP_WHY = ["{me} về quê ăn giỗ", "{me} đi công tác mấy hôm", "bà ngoại ốm nên {me} phải về", "{me} lên thăm thằng em", "cả nhà {me} đi nghỉ mát",
            "{me} có đám cưới đứa bạn", "sếp cử {me} đi họp", "{me} đưa mẹ đi khám", "{me} đi phỏng vấn ở đó", "con {me} nhập học",
            "{me} ra thăm ông bà", "{me} phải đi ký hợp đồng", "nhà {me} có giỗ", "{me} đi dự hội thảo"]


def trip_part(ctx: Ctx) -> Part:
    pair = ctx.rng.choice(CITY_PAIRS)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 4, 5, 6]))
    st = tickets_state(ctx, pair, day)
    ctx.install("train_bus_tickets", st)
    kind = ctx.pick("train", "bus")
    trips = [t for t in st["trips"] if (t["origin"], t["destination"]) == pair and t["type"] == kind]
    if not trips:
        raise Skip("no trip")
    seats = ctx.rng.choice([1, 1, 2, 2, 3, 4])
    how = ctx.pick("earliest", "cheapest", "time", "time")
    key = (lambda t: t["price"]) if how == "cheapest" else (lambda t: t["depart"])
    trip = min(trips, key=key) if how != "time" else ctx.rng.choice(trips)
    if sum(key(t) == key(trip) for t in trips) > 1:
        raise Skip("tie")
    if seats > trip["seats_left"]:
        raise Skip("not enough seats")
    hh, mm = map(int, trip["depart"].split(":"))
    when = at(ctx, day, hh, mm)
    word = "vé tàu" if kind == "train" else "vé xe khách"
    a, b = _city(ctx, pair[0]), _city(ctx, pair[1])
    n = fix(ctx, count(ctx, seats), [count(ctx, k) for k in (1, 2, 3, 4)])
    pref = {"earliest": "chuyến sớm nhất", "cheapest": "chuyến rẻ nhất", "time": f"chuyến {say_time(hh, mm, ctx.rng)}"}[how]
    station = f"{'Ga' if kind == 'train' else 'Bến xe'} {pair[0]}"
    part = Part("", None, when=when, where=station, what=f"đi {pair[1]}", done=f"đã đặt {word} đi {b} {day_of(ctx, day)} rồi",
                lead=tuple(w.format(me=me(ctx)) for w in TRIP_WHY), refs=("đó", "ấy", "tàu chạy" if kind == "train" else "xe chạy"),
                place=("ga", "ga tàu", "nhà ga") if kind == "train" else ("bến xe", "bến"))
    search = {"origin": pair[0], "destination": pair[1], "date": day.strftime("%Y-%m-%d"), "type": kind}
    if ctx.chance(0.42):
        ask = ctx.pick(f"{day_of(ctx, day)} có {'tàu' if kind == 'train' else 'xe khách'} nào từ {a} đi {b} không",
                       f"tìm {word} {a} đi {b} {day_of(ctx, day)} cho {me(ctx)}", f"coi giùm {day_of(ctx, day)} {a} ra {b} có chuyến nào")
        ctx.past(ask, f"Dạ có {len(trips)} chuyến, chuyến sớm nhất lúc {min(t['depart'] for t in trips)} ạ.", ("train_bus_tickets.search", search))
        part.text = ctx.pick(f"vậy đặt cho {me(ctx)} {n} vé {pref} đó", f"ừ, lấy {n} vé {pref} nha", f"ừ được, {pref} đi, {n} vé",
                             f"thế chốt {pref}, đặt {n} vé giùm {me(ctx)}", f"{pref} hợp với {me(ctx)} đó, giữ {n} chỗ", f"ừ lấy {pref}, {me(ctx)} đi {n} người")
        part.lead = ()
        part.run = lambda: ctx.call("train_bus_tickets.book", trip_id=trip["id"], seats=seats)
        return part
    part.text = ctx.pick(f"đặt {n} {word} {a} đi {b} {day_of(ctx, day)}, {pref}", f"{day_of(ctx, day)} {me(ctx)} đi {b}, lấy {n} {word} từ {a}, {pref}",
                         f"mua {n} {word} ra {b} {day_of(ctx, day)}, đi từ {a}, chọn {pref}", f"tìm {word} từ {a} đi {b} {day_of(ctx, day)} rồi đặt {n} vé {pref}",
                         f"{me(ctx)} cần {n} {word} {day_of(ctx, day)} từ {a} tới {b}, lấy {pref} giùm", f"coi {day_of(ctx, day)} {a} đi {b} có {word} không, có thì đặt {n} vé {pref}")

    def run():
        ctx.call("train_bus_tickets.search", **search)
        ctx.call("train_bus_tickets.book", trip_id=trip["id"], seats=seats)
    part.run = run
    return part


@template("train_bus_tickets", 3.8)
def r25_trip(ctx: Ctx):
    compose(ctx, trip_part(ctx), {"park": 6, "ride": 4, "calendar": 2.5, "reminder": 2, "task": 2, "message": 2, "weather": 1.5, "alarm": 1, "call": 0.5}, 0.6)


@template("train_bus_tickets", 1.3)
def r25_trip_cancel(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    day = ctx.now + timedelta(days=ctx.rng.choice([2, 3, 4]))
    st = tickets_state(ctx, pair, day, n_bookings=1)
    ctx.install("train_bus_tickets", st)
    b = _city(ctx, pair[1])
    whys = [f"{me(ctx)} chuyển sang đi máy bay", "việc bên đó hoãn", f"sếp đổi lịch, {me(ctx)} không đi nữa", "nhà có việc đột xuất", "con bé nhà ốm",
            f"bạn {me(ctx)} cho đi nhờ xe", "họp dời sang tuần sau", f"{me(ctx)} xin nghỉ không được"]
    asks = [f"huỷ giùm cái vé đi {b}", f"huỷ vé đi {b} {me(ctx)} đặt hôm trước", f"cái vé ra {b} ấy, huỷ đi", f"trả lại vé đi {b} cho {me(ctx)}",
            f"vé {b} đã đặt thì huỷ luôn", f"bỏ chuyến đi {b}, huỷ vé giùm"]
    main = Part(mix(ctx, whys, asks),
                lambda: (ctx.call("train_bus_tickets.my_bookings"), ctx.call("train_bus_tickets.cancel", booking_id=st["bookings"][0]["id"])),
                done=f"{me(ctx)} huỷ chuyến đi {b} rồi", what=f"huỷ vé đi {b}")
    compose(ctx, main, {"message": 4, "call": 2, "note": 1, "reminder": 1}, 0.4)


@template("train_bus_tickets", 0.5)
def r25_trip_bookings(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    ctx.install("train_bus_tickets", tickets_state(ctx, pair, ctx.now + timedelta(days=3), n_bookings=ctx.rng.randint(1, 2)))
    b = _city(ctx, pair[1])
    main = Part(ctx.pick(f"{me(ctx)} quên mất mình đặt vé mấy giờ rồi, coi lại vé tàu xe đã đặt giùm", f"kiểm tra giúp mấy cái vé {me(ctx)} đã đặt, xem ngày nào đi",
                         f"vé đi {b} của {me(ctx)} chuyến mấy giờ vậy, mở ra xem", f"{me(ctx)} đặt vé đi {b} chưa ta, coi lại danh sách vé đã đặt",
                         f"mở mấy vé tàu xe {me(ctx)} đang có ra coi, không nhớ ngồi toa nào", f"vé {me(ctx)} đặt tuần trước còn hiệu lực không, liệt kê ra giùm"),
                lambda: ctx.call("train_bus_tickets.my_bookings"))
    compose(ctx, main, {"reminder": 1, "task": 1}, 0.25)


# -- parking --------------------------------------------------------------------------------------------------------
LOTS = [("Nhà hát Sông Hồng", ["Bãi xe Bến Sông", "Hầm xe Sông Hồng"]), ("Ga Hà Nội", ["Bãi xe Trần Quý Cáp", "Bãi đỗ phía Tây ga"]),
        ("sân bay", ["Bãi đỗ P3 sân bay", "Bãi xe dài ngày ga quốc nội"]), ("Rạp Kim Đồng", ["Hầm xe Kim Đồng", "Bãi xe ngõ Hàng Bài"]),
        ("chợ Đồng Xuân", ["Bãi xe Hàng Khoai", "Bãi đỗ Cầu Đông"]), ("bệnh viện Việt Tâm", ["Bãi xe cổng số 2", "Bãi đỗ Phương Liệt"]),
        ("Công viên Hòa Bình", ["Bãi xe cổng Bắc công viên", "Bãi đỗ Hồ Sen"]), ("Trung tâm thương mại Mây Trắng", ["Hầm B2 Mây Trắng", "Bãi xe Lê Thánh"]),
        ("Sân Lạch Tray", ["Bãi xe khán đài A", "Bãi đỗ Lạch Tray"]), ("Bến xe Giáp Bát", ["Bãi gửi xe Giáp Bát", "Bãi xe Kim Đồng 2"])]
PARK_WHY = ["chiều nay {me} lái xe đi", "{me} chở cả nhà đi", "hôm đó {me} đi ô tô", "{me} phải mang đồ nặng nên đi xe nhà", "chỗ đó khó kiếm chỗ đậu lắm",
            "{me} đưa bà đi nên phải đi ô tô", "lần trước {me} chạy vòng vòng mãi không có chỗ", "{me} mượn được xe của ông anh", "trời mưa nên {me} lấy ô tô đi",
            "{me} đi cùng khách nên lái xe"]


def lots_real(ctx: Ctx, n_active: int = 0):
    places = ctx.rng.sample(LOTS, ctx.rng.randint(2, 4))
    lots = []
    for area, names in places:
        for n in names:
            lots.append({"name": n, "address": f"{ctx.rng.randint(1, 150)} {n.split()[-1]}", "area": area,
                         "price_per_hour": ctx.rng.choice([10000, 15000, 20000, 25000, 30000, 40000, 50000]),
                         "available_spots": ctx.rng.choice([1, 3, 8, 15, 40])})
    for i, lot in zip(make_ids(ctx, ["lot", "pk", "p", "bai"], len(lots)), lots):
        lot["id"] = i
    sessions = []
    for i in range(n_active):
        lot = ctx.rng.choice(lots)
        start = at(ctx, ctx.now, max(0, ctx.now.hour - ctx.rng.randint(1, 3)))
        hours = ctx.rng.randint(2, 5)
        sessions.append({"id": f"park_{i + 1:02d}", "lot_id": lot["id"], "from_time": iso(start), "hours": hours,
                         "end_time": iso(start + timedelta(hours=hours)), "total": lot["price_per_hour"] * hours, "status": "reserved"})
    return {"lots": lots, "sessions": sessions}, places


def park_part(ctx: Ctx) -> Part:
    st, places = lots_real(ctx)
    ctx.install("parking", st)
    area, _ = ctx.rng.choice(places)
    lots = [x for x in st["lots"] if x["area"] == area]
    hours = ctx.rng.choice([1, 2, 2, 3, 4, 5])
    start = at(ctx, ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1, 2])), ctx.rng.choice([7, 8, 9, 10, 14, 15, 18, 19]), ctx.rng.choice([0, 0, 30]))
    if start <= ctx.now:
        start += timedelta(days=1)
    t_said = fix(ctx, clock(ctx, start), [clock(ctx, start + timedelta(minutes=m)) for m in (-60, -30, 30, 60)])
    when = f"từ {t_said} {day_of(ctx, start)}"
    h = fix(ctx, f"{count(ctx, hours)} tiếng", [f"{count(ctx, k)} tiếng" for k in (1, 2, 3, 4)])
    if ctx.chance(0.4):
        lot = min(lots, key=lambda x: x["price_per_hour"])
        if sum(x["price_per_hour"] == lot["price_per_hour"] for x in lots) > 1:
            raise Skip("tie")
        text = ctx.pick(f"giữ cho {me(ctx)} chỗ đỗ rẻ nhất quanh {area}, {when}, gửi {h}", f"tìm bãi nào rẻ nhất gần {area} rồi đặt chỗ {when}, {h}",
                        f"quanh {area} bãi nào giá mềm nhất thì đặt cho {me(ctx)}, gửi {when}, khoảng {h}", f"kiếm chỗ gửi xe gần {area}, lấy bãi rẻ nhất, {when}, {h}")
        near = area
    else:
        lot = ctx.rng.choice(lots)
        text = ctx.pick(f"giữ một chỗ ở {lot['name']} gần {area}, {when}, {me(ctx)} gửi {h}", f"đặt chỗ đỗ xe ở {lot['name']} chỗ {area}, {when}, gửi {h}",
                        f"gần {area} có {lot['name']} đó, giữ chỗ {when}, {h} thôi", f"coi bãi quanh {area} rồi đặt {lot['name']} cho {me(ctx)}, {when}, gửi {h}",
                        f"{me(ctx)} quen gửi ở {lot['name']} gần {area}, đặt trước một chỗ {when}, {h}")
        near = area

    def run():
        ctx.call("parking.find", near=near)
        ctx.call("parking.reserve", lot_id=lot["id"], from_time=iso(start), hours=hours)
    return Part(text, run, when=start, where=lot["name"], what=f"gửi xe ở {lot['name']}", done=f"{me(ctx)} gửi xe ở {lot['name']} {when}",
                lead=tuple(w.format(me=me(ctx)) for w in PARK_WHY), refs=("đó", "ấy", "gửi xe"), place=("bãi đó", "chỗ gửi xe", "bãi xe đó"))


@template("parking", 3.4)
def r25_park(ctx: Ctx):
    compose(ctx, park_part(ctx), {"route": 5, "message": 3, "task": 2, "reminder": 1.5, "calendar": 1.5, "weather": 0.6, "alarm": 0.5}, 0.6)


@template("parking", 1.4)
def r25_park_end(ctx: Ctx):
    st, _ = lots_real(ctx, n_active=1)
    ctx.install("parking", st)
    lot = next(x for x in st["lots"] if x["id"] == st["sessions"][0]["lot_id"])
    whys = [f"{me(ctx)} lấy xe ra", f"xong việc sớm, {me(ctx)} rời bãi", f"{me(ctx)} đang chạy ra khỏi {lot['name']}", "họp xong sớm hơn dự kiến",
            f"xe {me(ctx)} vừa qua cổng {lot['name']}", f"{me(ctx)} đón con xong", f"{me(ctx)} không gửi nữa đâu", "khám xong sớm"]
    asks = [f"kết thúc lượt gửi ở {lot['name']} đi", "chấm dứt phiên đỗ xe giùm", "tính tiền gửi xe luôn đi", f"đóng phiên gửi xe đang chạy cho {me(ctx)}",
            "tất toán lượt gửi xe hiện tại", f"dừng tính giờ gửi xe ở {lot['name']}", f"trả chỗ ở {lot['name']} giùm {me(ctx)}"]
    main = Part(mix(ctx, whys, asks),
                lambda: (ctx.call("parking.list_sessions"), ctx.call("parking.end_session", session_id=st["sessions"][0]["id"])),
                done=f"{me(ctx)} lấy xe rồi, đang về", what="lấy xe ở bãi")
    compose(ctx, main, {"message": 4, "call": 2, "reminder": 1, "note": 1}, 0.4)


@template("parking", 0.4)
def r25_park_find(ctx: Ctx):
    st, places = lots_real(ctx)
    ctx.install("parking", st)
    area = ctx.rng.choice(places)[0]
    main = Part(ctx.pick(f"lát {me(ctx)} chạy xe qua {area}, coi quanh đó có bãi nào còn chỗ không", f"gần {area} gửi ô tô ở đâu được, giá sao",
                         f"xem giúp bãi đỗ xe quanh {area}, chỗ nào rẻ thì báo {me(ctx)}", f"{me(ctx)} sắp tới {area} mà chưa biết đỗ xe đâu, tìm bãi giùm",
                         f"chỗ {area} có những bãi gửi xe nào, giá mỗi tiếng bao nhiêu", f"tối nay {me(ctx)} lái xe ra {area}, kiếm trước chỗ đậu xe"), lambda: ctx.call("parking.find", near=area), where=area, place=("đó", "chỗ đó"))
    compose(ctx, main, {"route": 3, "reminder": 1}, 0.4)


# -- public transit ---------------------------------------------------------------------------------------------
@template("public_transit", 1.5)
def r25_transit_route(ctx: Ctx):
    st = transit_state(ctx)
    ctx.install("public_transit", st)
    r = ctx.rng.choice(st["routes"])
    a, b = ctx.rng.sample(r["stops"], 2)
    origin, a_said = (ctx.profile["home_address"], "nhà") if r.get("aliases") and ctx.chance(0.5) else (a, a)
    go = lambda: ctx.call("public_transit.find_routes", origin=origin, destination=b)
    if ctx.chance(0.5):  # an appointment: follow-ups can count back from it
        need = at(ctx, ctx.now + timedelta(days=1), ctx.rng.choice([8, 9, 10, 14, 15, 16, 17]), ctx.rng.choice([0, 15, 30, 45]))
        t = fix(ctx, clock(ctx, need), [clock(ctx, need + timedelta(minutes=m)) for m in (-30, 30, 60)])
        main = Part(ctx.pick(f"{day_of(ctx, need)} {me(ctx)} phải có mặt ở {b} lúc {t}, tìm xe buýt hay metro từ {a_said} tới đó",
                             f"{me(ctx)} có hẹn ở {b} {t} {day_of(ctx, need)}, coi đi phương tiện công cộng từ {a_said} thì bắt tuyến nào"),
                    go, when=need, where=b, what=f"đi {b}", refs=("đó", "hẹn"), place=("đó", "chỗ hẹn"))
        compose(ctx, main, {"reminder": 5, "calendar": 3, "alarm": 1, "message": 1}, 0.65)
        return
    main = Part(ctx.pick(f"từ {a_said} qua {b} đi phương tiện công cộng thì bắt tuyến nào, {me(ctx)} không muốn đổi xe nhiều",
                         f"xe {me(ctx)} đem đi sửa rồi, coi từ {a_said} đi {b} có tuyến buýt nào không", f"chỉ {me(ctx)} cách đi xe buýt từ {a_said} đến {b}"),
                go, where=b, what=f"đi {b}", place=("đó", "chỗ đó"))
    compose(ctx, main, {"route": 3, "reminder": 2, "task": 1}, 0.45)


@template("public_transit", 0.9)
def r25_transit_next(ctx: Ctx):
    st = transit_state(ctx)
    ctx.install("public_transit", st)
    d = ctx.rng.choice(st["departures"])
    route = next(r for r in st["routes"] if r["id"] == d["route"])
    num = route["name"].replace("Tuyến ", "")
    if ctx.chance(0.5):
        said = f"xe {num}" if route["type"] == "bus" else route["name"].lower()
        text = ctx.pick(f"{me(ctx)} đang đứng ở trạm {d['stop']}, {said} bao lâu nữa tới", f"chuyến {said} kế tiếp ở trạm {d['stop']} mấy giờ, {me(ctx)} sợ trễ",
                        f"{said} ở trạm {d['stop']} còn chuyến nào sắp tới không", f"mấy giờ thì {said} ghé trạm {d['stop']}, {me(ctx)} canh ra cho kịp",
                        f"coi giờ {said} chạy qua trạm {d['stop']} giùm, trời sắp mưa rồi")
        run = lambda: ctx.call("public_transit.next_departures", stop=d["stop"], route=num if route["type"] == "bus" else route["name"])
    else:
        text = ctx.pick(f"{me(ctx)} sắp ra trạm {d['stop']}, coi ở đó sắp có chuyến nào", f"trạm {d['stop']} giờ này còn xe không, xem giờ chạy giùm",
                        f"sắp tới có những chuyến nào qua trạm {d['stop']}", f"{me(ctx)} tan làm trễ quá, trạm {d['stop']} còn chuyến nào chạy không",
                        f"liệt kê mấy chuyến sắp tới ở trạm {d['stop']} cho {me(ctx)}")
        run = lambda: ctx.call("public_transit.next_departures", stop=d["stop"])
    compose(ctx, Part(text, run, done=f"{me(ctx)} đang chờ xe ở trạm {d['stop']}", what="chờ xe"), {"message": 3, "call": 2, "reminder": 2}, 0.45)


@template("public_transit", 1.5)
def r25_transit_topup(ctx: Ctx):
    ctx.install("public_transit", transit_state(ctx))
    amount = ctx.rng.choice([50000, 100000, 100000, 200000, 150000, 300000])
    a = fix(ctx, say_money(amount, ctx.rng), [say_money(x, ctx.rng) for x in (50000, 100000, 200000)])
    whys = [f"thẻ xe buýt của {me(ctx)} sắp hết tiền", f"tuần này {me(ctx)} đi metro suốt", f"mai {me(ctx)} đi làm bằng buýt", f"thẻ đi xe của {me(ctx)} còn có mấy nghìn",
            f"tháng này {me(ctx)} để xe máy ở nhà, đi buýt cho khoẻ", "sáng nay quẹt thẻ thấy báo sắp hết", f"con {me(ctx)} mượn thẻ đi học cả tuần"]
    asks = [f"nạp {a} vào thẻ", f"nạp thẻ {a} đi", f"nạp {a} vô thẻ đi xe giùm", f"bỏ thêm {a} vào thẻ xe buýt", f"nạp cho {me(ctx)} {a} tiền thẻ",
            f"nạp tiền thẻ metro, {a}"]
    main = Part(mix(ctx, whys, asks), lambda: ctx.call("public_transit.topup_card", amount=amount),
                what="nạp thẻ xe buýt", done=f"đã nạp {say_money(amount, ctx.rng)} vào thẻ xe")
    compose(ctx, main, {"reminder": 2, "note": 1, "task": 1, "shopping": 0.5}, 0.25)


# -- recipes, pantry and grocery ------------------------------------------------------------------------------
COOK_WHY = ["tối nay nhà {me} có khách", "mai {me} đãi mấy người bạn", "cuối tuần bên nội qua ăn cơm", "con {me} đòi ăn món mới",
            "{me} muốn đổi món cho cả nhà", "trưa mai {me} nấu cơm mang đi làm", "bà xã {me} thèm món này", "{me} tập nấu ăn cho đỡ tốn tiền",
            "nhà {me} sắp làm giỗ", "{me} xem trên mạng thấy ngon quá", "bố mẹ vợ {me} sang chơi", "lâu rồi {me} chưa vào bếp"]


def recipe_part(ctx: Ctx, save: bool) -> Part:
    st = recipes_state(ctx)
    ctx.install("recipes", st)
    r = ctx.rng.choice(st["recipes"])
    s = r["name"][:1].lower() + r["name"][1:]
    servings = ctx.rng.choice([None, None, 2, 4, 6, 8])
    if save:
        text = ctx.pick(f"tìm công thức {s} rồi lưu lại cho {me(ctx)}", f"kiếm cách nấu {s}, thấy được thì cất vô mục đã lưu", f"món {s} nấu sao, tìm rồi lưu công thức lại",
                        f"{me(ctx)} muốn học nấu {s}, tra công thức rồi lưu vào mục yêu thích", f"lưu giùm công thức {s}, tìm trong app nấu ăn ấy",
                        f"tra món {s} trên app công thức, đánh dấu lưu lại để {me(ctx)} coi sau")
    else:
        text = ctx.pick(f"tìm công thức {s} giúp {me(ctx)}", f"coi cách nấu {s} thế nào", f"kiếm cho {me(ctx)} công thức món {s}", f"món {s} cần những nguyên liệu gì, tra giùm",
                        f"{me(ctx)} định làm {s}, tìm công thức xem", f"tra cách làm {s} trên app nấu ăn")
    if servings:
        text += ctx.pick(f", nấu cho {count(ctx, servings)} người", f", tính lượng cho {count(ctx, servings)} người ăn")

    def run():
        res = ctx.call("recipes.search", query=s, servings=servings)
        if save:
            ctx.call("recipes.save", recipe_id=res["recipes"][0]["id"])
    return Part(text, run, what=f"nấu {s}", done=f"{me(ctx)} định nấu {s}", lead=tuple(w.format(me=me(ctx)) for w in COOK_WHY),
                items=[(i["name"], None, "") for i in r["ingredients"]], refs=("đó", "ấy"))


@template("recipes", 2.3)
def r25_recipe(ctx: Ctx):
    compose(ctx, recipe_part(ctx, save=False), {"shopping": 5, "grocery": 4, "pantry": 3.5, "reminder": 2, "note": 1.5, "message": 0.5, "task": 0.5}, 0.6)


@template("recipes", 2.3)
def r25_recipe_save(ctx: Ctx):
    compose(ctx, recipe_part(ctx, save=True), {"shopping": 4, "grocery": 3.5, "pantry": 3, "reminder": 1.5, "note": 1, "task": 0.5, "message": 0.5}, 0.5)


@template("pantry", 1.6)
def r25_pantry_consume(ctx: Ctx):
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    options = [k for k, it in enumerate(st["items"]) if it["stock"] >= 2]
    if not options:
        raise Skip("empty pantry")
    k = ctx.rng.choice(options)
    it, said = st["items"][k], ctx.rng.choice(picks[k][2])
    qty = ctx.rng.randint(1, min(4, it["stock"]))
    n = fix(ctx, count(ctx, qty), [count(ctx, x) for x in (1, 2, 3, 4)])
    who = ctx.pick(me(ctx), "bà xã", "mẹ", "chồng " + me(ctx), "thằng út")
    left = it["stock"] - qty
    main = Part(ctx.pick(f"sáng nay {who} nấu ăn hết {n} {it['unit']} {said} rồi, trừ trong tủ bếp giùm", f"{who} vừa lấy {n} {it['unit']} {said} ra dùng, cập nhật tủ bếp đi",
                         f"ghi lại là bếp vừa dùng {n} {it['unit']} {said}", f"{said} trong bếp {who} xài mất {n} {it['unit']}, trừ đi nha",
                         f"bữa tối nay tốn {n} {it['unit']} {said}, giảm số trong tủ bếp cho đúng", f"trừ {n} {it['unit']} {said} khỏi kho bếp, {who} mới nấu xong",
                         f"{who} đem {n} {it['unit']} {said} cho hàng xóm rồi, sửa lại tồn trong bếp"),
                lambda: (ctx.call("pantry.list_items"), ctx.call("pantry.consume", item_id=it["id"], quantity=qty)),
                what=f"dùng {said}", done=f"nhà còn {left} {it['unit']} {said}", items=[(said, ctx.rng.choice([1, 2, 3]), it["unit"])], refs=("đó", "ấy"))
    compose(ctx, main, {"shopping": 6, "message": 1, "note": 0.5, "reminder": 0.5}, 0.45)


@template("pantry", 1.1)
def r25_pantry_restock(ctx: Ctx):
    ctx.require("shopping_list")
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    k = ctx.rng.randrange(len(picks))
    it, said = st["items"][k], ctx.rng.choice(picks[k][2])
    need = ctx.rng.choice([2, 3, 4, 5, 6])
    n = f"{count(ctx, need)} {it['unit']} {said}"
    needs = [f"mai {me(ctx)} cần {n}", f"{me(ctx)} định dùng {n}", f"cuối tuần nấu cỗ phải có {n}", f"món mai {me(ctx)} nấu hết {n}", f"tối nay làm tiệc cần {n}",
             f"mẹ dặn chuẩn bị {n}"]
    checks = ["coi tủ bếp còn đủ không, thiếu bao nhiêu thì ghi vô danh sách đi chợ", "nhà mà không đủ thì cho phần còn thiếu vào danh sách cần mua",
              "kiểm tra trong bếp, thiếu thì thêm đúng phần thiếu vào danh sách mua sắm", "xem tủ bếp còn mấy, chưa đủ thì bổ sung chỗ thiếu vào danh sách đi chợ, đủ rồi thì thôi",
              "mở tủ bếp ra đếm giùm, hụt bao nhiêu thì ghi bấy nhiêu vô danh sách mua", "trong bếp có sẵn bao nhiêu rồi, còn thiếu thì đưa phần thiếu vào danh sách đi chợ"]
    speak(ctx, f"{ctx.rng.choice(needs)}, {ctx.rng.choice(checks)}")
    ctx.call("pantry.list_items")
    if it["stock"] < need:
        ctx.call("shopping_list.add", name=said, quantity=need - it["stock"])


def grocery_part(ctx: Ctx) -> Part:
    st = grocery_state(ctx)
    ctx.install("grocery", st)
    prod, said, unit = _grocery_pick(ctx, st)
    qty = ctx.rng.choice([1, 1, 2, 2, 3, 4])
    n = fix(ctx, count(ctx, qty), [count(ctx, x) for x in (1, 2, 3)])
    args = {}
    tail = ""
    if ctx.chance(0.45) and ctx.profile.get("home_address"):
        args["address"] = ctx.profile["home_address"]
        tail = ctx.pick(", giao về nhà", ", ship về nhà cho " + me(ctx))
    if ctx.chance(0.35):
        t = at(ctx, ctx.now + timedelta(days=ctx.rng.choice([0, 1])), ctx.rng.choice([10, 11, 16, 17, 18, 19]))
        if t > ctx.now:
            args["delivery_time"] = iso(t)
            tail += ctx.pick(f", giao lúc {clock(ctx, t)} {day_of(ctx, t)}", f", hẹn giao {clock(ctx, t)} {day_of(ctx, t)}")
    text = ctx.pick(f"đặt {n} {unit} {said} trên app đi chợ rồi thanh toán luôn{tail}", f"nhà hết {said} rồi, mua {n} {unit}, đặt hàng luôn{tail}",
                    f"lấy cho {me(ctx)} {n} {unit} {said}, chốt đơn đi chợ luôn{tail}", f"lên app đi chợ tìm {said}, bỏ {n} {unit} vào giỏ rồi đặt{tail}",
                    f"đi chợ online giùm {me(ctx)}, {n} {unit} {said}, thanh toán luôn{tail}", f"mua {said} trên app đi chợ, {n} {unit}, xong chốt đơn{tail}")

    def run():
        ctx.call("grocery.search", query=said)
        ctx.call("grocery.add_to_cart", product_id=prod["id"], quantity=qty)
        ctx.call("grocery.checkout", **args)
    return Part(text, run, when=datetime.fromisoformat(args["delivery_time"]) if "delivery_time" in args else None, what="nhận hàng đi chợ",
                done=f"{me(ctx)} đặt {said} rồi", lead=tuple(w.format(me=me(ctx)) for w in COOK_WHY[:4]), refs=("giao hàng", "đó"))


@template("grocery", 2.2)
def r25_grocery(ctx: Ctx):
    compose(ctx, grocery_part(ctx), {"pantry": 4, "message": 2, "calendar": 1.5, "shopping": 1.5, "reminder": 1, "note": 0.5, "call": 0.5}, 0.5)


@template("grocery", 1.2)
def r25_pantry_then_grocery(ctx: Ctx):
    pst, picks = pantry_state(ctx)
    ctx.install("pantry", pst)
    main = grocery_part(ctx)
    options = [k for k, it in enumerate(pst["items"]) if it["stock"] >= 1]
    if not options:
        raise Skip("empty pantry")
    k = ctx.rng.choice(options)
    it, said = pst["items"][k], ctx.rng.choice(picks[k][2])
    qty = ctx.rng.randint(1, min(3, it["stock"]))
    first = Part(ctx.pick(f"{me(ctx)} vừa nấu hết {count(ctx, qty)} {it['unit']} {said}, trừ trong tủ bếp", f"trừ {count(ctx, qty)} {it['unit']} {said} trong bếp đi, {me(ctx)} mới dùng"),
                 lambda: (ctx.call("pantry.list_items"), ctx.call("pantry.consume", item_id=it["id"], quantity=qty)))
    speak(ctx, join(ctx, [first, main]))
    first.run()
    main.run()


# -- ecommerce --------------------------------------------------------------------------------------------------
@template("ecommerce", 1.9)
def r25_shop_return(ctx: Ctx):
    st, spoken = ecommerce_state(ctx, orders=["delivered", ctx.pick("placed", "shipping", "delivered")])
    ctx.install("ecommerce", st)
    o, name = st["orders"][0], spoken[0]
    reason, said = ctx.rng.choice([("wrong_item", "shop giao sai mẫu"), ("damaged", "mở ra thấy bị vỡ"), ("damaged", "dùng hai hôm đã hỏng"),
                                   ("changed_mind", f"{me(ctx)} không cần nữa"), ("wrong_item", "giao nhầm màu"), ("damaged", "hộp móp, hàng trầy hết")])
    main = Part(ctx.pick(f"cái {name} {me(ctx)} mua hôm trước {said}, làm yêu cầu trả hàng giùm", f"trả lại đơn {name} đi, {said}",
                         f"{name} nhận rồi mà {said}, gửi yêu cầu hoàn tiền cho {me(ctx)}", f"đơn {name} vừa nhận, {said}, {me(ctx)} muốn trả",
                         f"{said} nên {me(ctx)} trả cái {name}, tạo yêu cầu trả hàng đi", f"làm thủ tục trả {name} trên sàn giùm, lý do là {said}",
                         f"{me(ctx)} bực cái đơn {name} quá, {said}, cho trả lại"),
                lambda: (ctx.call("ecommerce.order_status"), ctx.call("ecommerce.request_return", order_id=o["id"], reason=reason)),
                what=f"trả {name}", done=f"đã gửi yêu cầu trả {name}", refs=("đó", "ấy"))
    compose(ctx, main, {"note": 2, "task": 2, "shopping": 2, "reminder": 1, "message": 1}, 0.28)


@template("ecommerce", 0.9)
def r25_shop_cancel(ctx: Ctx):
    st, spoken = ecommerce_state(ctx, orders=[ctx.pick("placed", "shipping"), "delivered"])
    ctx.install("ecommerce", st)
    o, name = st["orders"][0], spoken[0]
    whys = [f"{me(ctx)} tìm được chỗ bán rẻ hơn", f"{me(ctx)} đổi ý", "đặt nhầm màu", f"bạn {me(ctx)} tặng một cái y hệt", "chờ lâu quá chưa thấy giao",
            f"tháng này {me(ctx)} phải tiết kiệm"]
    asks = [f"huỷ đơn {name} đi", f"đơn {name} chưa giao thì huỷ giùm", f"huỷ cái đơn {name} đang chờ giao", f"bỏ đơn {name} trên sàn cho {me(ctx)}",
            f"không lấy {name} nữa, huỷ đơn giùm"]
    main = Part(mix(ctx, whys, asks),
                lambda: (ctx.call("ecommerce.order_status"), ctx.call("ecommerce.cancel_order", order_id=o["id"])),
                what=f"huỷ đơn {name}", done=f"đã huỷ đơn {name}")
    compose(ctx, main, {"note": 2, "shopping": 2, "message": 1, "task": 1}, 0.25)


@template("ecommerce", 1.3)
def r25_shop_buy(ctx: Ctx):
    st, _ = ecommerce_state(ctx)
    ctx.install("ecommerce", st)
    prod, said = _product(ctx, st)
    qty = ctx.rng.choice([1, 1, 1, 2, 3])
    pay, p_said = ctx.rng.choice([(None, ""), (None, ""), ("ewallet", ", trả bằng ví"), ("bank", ", chuyển khoản"), ("cod", ", nhận hàng mới trả tiền")])
    n = fix(ctx, count(ctx, qty), [count(ctx, x) for x in (1, 2, 3)])
    whys = ["cái cũ hỏng rồi", "sắp sinh nhật thằng em", f"{me(ctx)} cần cho chuyến đi tuần sau", "đang có mã giảm giá", "nhà mới chuyển còn thiếu",
            f"con {me(ctx)} xin mãi"]
    asks = [f"đặt {n} cái {said} trên sàn rồi thanh toán luôn{p_said}", f"mua giúp {me(ctx)} {n} {said}, chốt đơn luôn{p_said}",
            f"tìm {said}, cho {n} cái vào giỏ rồi đặt hàng{p_said}", f"lên sàn kiếm {said}, lấy {n} cái, thanh toán giùm{p_said}",
            f"mua {n} {said} trên sàn thương mại điện tử, đặt luôn{p_said}"]
    main = Part(mix(ctx, whys, asks, 0.4),
                lambda: (ctx.call("ecommerce.search", query=said), ctx.call("ecommerce.add_to_cart", product_id=prod["id"], quantity=qty),
                         ctx.call("ecommerce.checkout", payment=pay)),
                what=f"mua {said}", done=f"{me(ctx)} đặt {said} rồi")
    compose(ctx, main, {"note": 2, "message": 2, "task": 2, "shopping": 1.5, "reminder": 1}, 0.3)


@template("ecommerce", 0.4)
def r25_shop_status(ctx: Ctx):
    st, spoken = ecommerce_state(ctx, orders=[ctx.pick("placed", "shipping"), "delivered"])
    ctx.install("ecommerce", st)
    main = Part(ctx.pick(f"đơn {spoken[0]} {me(ctx)} đặt mấy hôm rồi chưa thấy đâu, kiểm tra xem tới đâu rồi", f"coi mấy đơn hàng gần đây của {me(ctx)} giao tới đâu",
                         f"cái {spoken[0]} bao giờ mới giao vậy, xem trạng thái đơn giùm", f"shop gửi {spoken[0]} cho {me(ctx)} chưa, tra đơn giùm",
                         f"{me(ctx)} đang ngóng {spoken[0]}, coi đơn đang ở khâu nào", f"liệt kê tình trạng các đơn {me(ctx)} đặt trên sàn"),
                lambda: ctx.call("ecommerce.order_status"))
    compose(ctx, main, {"reminder": 1, "task": 1}, 0.15)


# -- stocks -----------------------------------------------------------------------------------------------------
COMPANIES = [("BMK", "Bánh Mứt Kinh Bắc", 42000, 61000), ("TLS", "Thép Long Sơn", 18000, 27000), ("NHV", "Nhựa Hải Vân", 31000, 44000),
             ("DTC", "Dệt Tân Châu", 12000, 19000), ("VGR", "Vận tải Gió Rừng", 55000, 73000), ("SKH", "Sữa Khánh Hòa", 64000, 88000),
             ("CPN", "Cà phê Nắng", 25000, 38000), ("XDM", "Xây dựng Đông Mỹ", 15000, 24000), ("GMT", "Gốm Minh Tân", 47000, 66000),
             ("PHD", "Phân bón Hưng Điền", 21000, 33000), ("TKV", "Thủy sản Kênh Vàng", 36000, 52000), ("DLB", "Du lịch Biển Xanh", 28000, 41000),
             ("MTD", "May Thành Đạt", 19000, 29000), ("HCG", "Hóa chất Cầu Giấy Mới", 71000, 94000)]


def stocks_real(ctx: Ctx):
    picks = ctx.rng.sample(COMPANIES, ctx.rng.randint(6, 10))
    quotes = [{"symbol": s, "name": n, "price": ctx.rng.randrange(lo, hi, 100), "change_pct": round(ctx.rng.uniform(-4, 4), 2)}
              for s, n, lo, hi in picks]
    held = ctx.rng.sample(quotes, ctx.rng.randint(2, 4))
    holdings = [{"symbol": q["symbol"], "name": q["name"], "quantity": ctx.rng.choice([100, 200, 300, 500, 1000, 1500]),
                 "avg_price": int(q["price"] * ctx.rng.uniform(0.8, 1.15) // 100 * 100), "price": q["price"]} for q in held]
    return {"holdings": holdings, "orders": [], "alerts": [], "quotes": quotes}


def sym(ctx: Ctx, q: dict) -> str:
    return ctx.pick(f"mã {q['symbol']}", f"cổ phiếu {q['symbol']}", q["symbol"], f"{q['symbol']} của {q['name']}")


@template("stocks", 1.3)
def r25_stock_order(ctx: Ctx):
    st = stocks_real(ctx)
    ctx.install("stocks", st)
    buy = ctx.chance(0.55)
    qty = ctx.rng.choice([100, 100, 200, 300, 500, 1000])
    q = ctx.rng.choice(st["quotes"]) if buy else None
    if not buy:
        h = ctx.rng.choice([x for x in st["holdings"] if x["quantity"] >= qty] or [None])
        if h is None:
            raise Skip("nothing to sell")
        q = next(x for x in st["quotes"] if x["symbol"] == h["symbol"])
    n = fix(ctx, f"{count(ctx, qty, 0.5)} cổ", [f"{count(ctx, x, 0.5)} cổ" for x in (100, 200, 500)])
    price = int(q["price"] * ctx.rng.uniform(0.96, 1.04) // 100 * 100) if ctx.chance(0.5) else None
    p_said = f", giá {say_money(price, ctx.rng)} một cổ" if price else ctx.pick(", giá thị trường", "")
    why = ctx.pick(f"{me(ctx)} thấy {q['symbol']} đang ngon", "nghe tin sắp chia cổ tức", f"{me(ctx)} cần gom tiền mặt", "ông anh mách mã này", "đang lãi thì chốt bớt")
    main = Part(ctx.pick(f"{why}, đặt lệnh {'mua' if buy else 'bán'} {n} {sym(ctx, q)}{p_said}", f"{'mua vào' if buy else 'bán ra'} {n} {sym(ctx, q)} cho {me(ctx)}{p_said}",
                         f"vô lệnh {'mua' if buy else 'bán'} {sym(ctx, q)}, {n}{p_said}"),
                lambda: ctx.call("stocks.place_order", symbol=q["symbol"], side="buy" if buy else "sell", quantity=qty, price=price),
                what=f"{'mua' if buy else 'bán'} {q['symbol']}", done=f"{me(ctx)} vừa {'mua' if buy else 'bán'} {qty} cổ {q['symbol']}")
    compose(ctx, main, {"note": 3, "call": 2, "message": 1.5, "reminder": 1.5, "task": 1}, 0.4)


@template("stocks", 1.5)
def r25_stock_alert(ctx: Ctx):
    st = stocks_real(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice(st["quotes"])
    up = ctx.chance(0.5)
    price = int(q["price"] * (1.08 if up else 0.92) // 1000 * 1000)
    word = ctx.pick("lên trên", "vượt", "qua mốc") if up else ctx.pick("xuống dưới", "rớt dưới", "thủng mốc")
    p = fix(ctx, say_money(price, ctx.rng), [say_money(price + d, ctx.rng) for d in (-2000, 2000, 5000)])
    main = Part(ctx.pick(f"{me(ctx)} đang canh {sym(ctx, q)}, khi nào {word} {p} thì báo {me(ctx)}", f"đặt cảnh báo giá cho {sym(ctx, q)}, {word} {p} là báo liền",
                         f"ba {me(ctx)} dặn theo dõi {q['symbol']}, hễ {word} {p} thì báo", f"tạo cảnh báo khi {sym(ctx, q)} {word} {p}",
                         f"{me(ctx)} không ngồi canh bảng được, {q['symbol']} mà {word} {p} thì nhắc {me(ctx)}",
                         f"cài báo giá {q['symbol']}, mốc {p}, {word} mốc đó thì kêu {me(ctx)}"),
                lambda: ctx.call("stocks.set_price_alert", symbol=q["symbol"], price=price, direction="above" if up else "below"),
                what=f"canh giá {q['symbol']}", done=f"đã đặt cảnh báo giá {q['symbol']}")
    compose(ctx, main, {"note": 3, "call": 2, "message": 1.5, "reminder": 1}, 0.4)


@template("stocks", 0.6)
def r25_stock_sell_part(ctx: Ctx):
    st = stocks_real(ctx)
    ctx.install("stocks", st)
    h = ctx.rng.choice([x for x in st["holdings"] if x["quantity"] % 200 == 0] or [None])
    if h is None:
        raise Skip("odd quantity")
    half = ctx.chance(0.5)
    qty = h["quantity"] // 2 if half else h["quantity"]
    text = ctx.pick(f"{me(ctx)} đang giữ {h['symbol']} đó, bán {'một nửa' if half else 'hết'} đi", f"coi {me(ctx)} còn bao nhiêu {h['symbol']} rồi bán {'phân nửa' if half else 'sạch'} giùm",
                    f"số {h['symbol']} trong danh mục, xả {'một nửa' if half else 'hết'} luôn, giá thị trường")
    main = Part(text, lambda: (ctx.call("stocks.get_portfolio"), ctx.call("stocks.place_order", symbol=h["symbol"], side="sell", quantity=qty)),
                what=f"bán {h['symbol']}", done=f"{me(ctx)} bán {qty} cổ {h['symbol']} rồi")
    compose(ctx, main, {"note": 3, "call": 2, "message": 1.5, "reminder": 1}, 0.4)


@template("stocks", 0.9)
def r25_stock_cond(ctx: Ctx):
    st = stocks_real(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice(st["quotes"])
    below = ctx.chance(0.5)
    limit = int(q["price"] * ctx.rng.choice([0.95, 1.05]) // 1000 * 1000)
    qty = ctx.rng.choice([100, 200, 500])
    cond = f"{'dưới' if below else 'trên'} {say_money(limit, ctx.rng)}"
    speak(ctx, ctx.pick(f"coi {sym(ctx, q)} giờ bao nhiêu, {cond} thì mua {count(ctx, qty, 0.5)} cổ, không thì thôi khỏi",
                     f"nếu {q['symbol']} đang {cond} thì vô lệnh mua {count(ctx, qty, 0.5)} cổ cho {me(ctx)}, còn không thì để đó",
                     f"{me(ctx)} muốn gom thêm {q['symbol']}, mà chỉ khi giá {cond} thôi, được thì mua {count(ctx, qty, 0.5)} cổ"))
    ctx.call("stocks.get_quote", symbol=q["symbol"])
    if (q["price"] < limit) if below else (q["price"] > limit):
        ctx.call("stocks.place_order", symbol=q["symbol"], side="buy", quantity=qty)


@template("stocks", 0.5)
def r25_stock_look(ctx: Ctx):
    st = stocks_real(ctx)
    ctx.install("stocks", st)
    if ctx.chance(0.5):
        q = ctx.rng.choice(st["quotes"])
        main = Part(ctx.pick(f"sáng giờ {me(ctx)} bận chưa coi bảng điện, {sym(ctx, q)} đang giá bao nhiêu", f"{q['symbol']} hôm nay lên hay xuống vậy, xem giùm",
                             f"coi giá {sym(ctx, q)} cho {me(ctx)} cái", f"{sym(ctx, q)} giờ giao dịch quanh mức nào", f"tra giá {sym(ctx, q)}, {me(ctx)} đang tính mua",
                             f"nghe đồn {q['symbol']} tăng mạnh, xem giá hiện tại giùm"), lambda: ctx.call("stocks.get_quote", symbol=q["symbol"]), what=f"giá {q['symbol']}")
    else:
        main = Part(ctx.pick(f"danh mục của {me(ctx)} giờ lời lỗ sao rồi, mở ra xem", f"{me(ctx)} đang giữ những mã nào, mỗi mã bao nhiêu cổ",
                             "kiểm tra danh mục chứng khoán giùm, lâu rồi chưa ngó", f"mở danh mục đầu tư của {me(ctx)} ra coi",
                             f"tài khoản chứng khoán của {me(ctx)} đang có những cổ phiếu gì", "thị trường đỏ quá, coi danh mục còn lại bao nhiêu"), lambda: ctx.call("stocks.get_portfolio"), what="danh mục cổ phiếu")
    compose(ctx, main, {"reminder": 2, "note": 1, "task": 1}, 0.35)


@template("stocks", 0.6, "ask")
def r25_stock_ask(ctx: Ctx):
    st = stocks_real(ctx)
    ctx.install("stocks", st)
    h = ctx.rng.choice(st["holdings"])
    speak(ctx, ctx.pick(f"{me(ctx)} đang cần tiền, bán bớt {h['symbol']} đi", f"mã {h['symbol']} lãi rồi, chốt bớt một ít cho {me(ctx)}",
                        f"xả bớt {h['symbol']} trong danh mục giùm {me(ctx)}", f"{h['symbol']} lên kha khá rồi, bán ra một phần đi",
                        f"cắt bớt mã {h['symbol']} cho {me(ctx)}, giữ nhiều quá cũng lo", f"đặt lệnh bán {h['symbol']} giùm, {me(ctx)} muốn giảm tỉ trọng mã này"))
    ctx.call("stocks.get_portfolio")
    ctx.ask("stocks.place_order", "quantity")


# -- translator -------------------------------------------------------------------------------------------------
SAYINGS = {
    "lịch giao hàng đã thay đổi": {"en": "The delivery schedule has changed", "ja": "配送スケジュールが変更されました", "ko": "배송 일정이 변경되었습니다", "zh": "送货时间已更改", "fr": "Le calendrier de livraison a changé"},
    "xin vui lòng mang theo hộ chiếu": {"en": "Please bring your passport", "ja": "パスポートをお持ちください", "ko": "여권을 지참해 주세요", "zh": "请携带护照", "fr": "Veuillez apporter votre passeport"},
    "tôi sẽ đến đón bạn lúc bảy giờ": {"en": "I will pick you up at seven", "ja": "七時に迎えに行きます", "ko": "일곱 시에 데리러 갈게요", "zh": "我七点来接你", "fr": "Je viendrai vous chercher à sept heures"},
    "phòng họp ở tầng ba": {"en": "The meeting room is on the third floor", "ja": "会議室は三階です", "ko": "회의실은 삼 층에 있습니다", "zh": "会议室在三楼", "fr": "La salle de réunion est au troisième étage"},
    "cửa hàng đóng cửa lúc chín giờ tối": {"en": "The shop closes at nine in the evening", "ja": "店は午後九時に閉まります", "ko": "가게는 밤 아홉 시에 닫습니다", "zh": "商店晚上九点关门", "fr": "Le magasin ferme à vingt et une heures"},
    "cảm ơn vì đã chờ": {"en": "Thank you for waiting", "ja": "お待たせしました", "ko": "기다려 주셔서 감사합니다", "zh": "谢谢你的等待", "fr": "Merci d'avoir attendu"},
    "món này không cay": {"en": "This dish is not spicy", "ja": "この料理は辛くありません", "ko": "이 음식은 맵지 않아요", "zh": "这道菜不辣", "fr": "Ce plat n'est pas épicé"},
    "chuyến bay bị hoãn hai tiếng": {"en": "The flight is delayed by two hours", "ja": "フライトは二時間遅れています", "ko": "항공편이 두 시간 지연되었습니다", "zh": "航班延误两小时", "fr": "Le vol est retardé de deux heures"},
    "vui lòng gửi lại hóa đơn": {"en": "Please resend the invoice", "ja": "請求書を再送してください", "ko": "청구서를 다시 보내 주세요", "zh": "请重新发送发票", "fr": "Veuillez renvoyer la facture"},
    "hẹn gặp bạn ở sảnh khách sạn": {"en": "See you in the hotel lobby", "ja": "ホテルのロビーで会いましょう", "ko": "호텔 로비에서 만나요", "zh": "酒店大堂见", "fr": "Rendez-vous dans le hall de l'hôtel"},
}
TALK_WHY = ["{me} sắp gặp khách nước ngoài", "ông khách trọ nhà {me} không biết tiếng Việt", "{me} đang nhắn với đối tác", "con {me} hỏi bài mà {me} chịu",
            "mai {me} đón đoàn khách", "{me} cần dán thông báo cho khách thuê", "{me} đang trả lời thư của hãng", "bạn nước ngoài của {me} sang chơi",
            "{me} làm lễ tân mà gặp khách lạ", "{me} sắp đi du lịch bên đó"]


@template("translator", 2.2)
def r25_translate(ctx: Ctx):
    entries = [{"text": vi, "to_lang": lang, "translation": tr} for vi, d in SAYINGS.items() for lang, tr in d.items()]
    ctx.install("translator", {"dictionary": entries})
    text = ctx.rng.choice(list(SAYINGS))
    lang = ctx.rng.choice(["en", "en", "en", "ja", "ko", "zh", "fr"])
    name = ctx.rng.choice(LANGS[lang])
    main = Part(ctx.pick(f"dịch câu {text} sang {name} giúp {me(ctx)}", f"dịch giùm câu này qua {name}: {text}", f"câu {text} {name} nói làm sao",
                         f"{me(ctx)} muốn nói {text} bằng {name}, dịch giùm", f"chuyển câu {text} sang {name}", f"{name} thì câu {text} viết thế nào"),
                None, what="bản dịch", lead=tuple(w.format(me=me(ctx)) for w in TALK_WHY), refs=("đó", "ấy", "vừa rồi"), kind="translate")
    main.run = lambda: main.out.update(ctx.call("translator.translate", text=text, to_lang=lang))
    compose(ctx, main, {"email": 12, "note": 5, "message": 2.5}, 0.68)


# -- habits -----------------------------------------------------------------------------------------------------
@template("habit_tracker", 1.6)
def r25_habit(ctx: Ctx):
    st, picks = habits_state(ctx)
    ctx.install("habit_tracker", st)
    ks = ctx.rng.sample(range(len(picks)), 2 if len(picks) > 1 and ctx.chance(0.3) else 1)
    yesterday = ctx.chance(0.2)
    day = ctx.now - timedelta(days=1) if yesterday else ctx.now
    said = [ctx.rng.choice(picks[k][1]) for k in ks]
    both = " với ".join(said)
    d = "hôm qua" if yesterday else ctx.pick("hôm nay", "sáng nay", "nay")
    main = Part(ctx.pick(f"{d} {me(ctx)} đã {both} rồi đó, đánh dấu giùm", f"tích cho {me(ctx)} thói quen {both} {d}, làm đủ rồi",
                         f"{d} {me(ctx)} có {both}, ghi nhận vào app thói quen đi", f"thói quen {both} {d} {me(ctx)} làm rồi, đánh dấu vô",
                         f"ghi {d} {me(ctx)} hoàn thành {both}", f"{me(ctx)} vừa xong phần {both} của {d}, cập nhật app thói quen giùm",
                         f"{d} không bỏ {both} đâu nha, chấm cho {me(ctx)} một ngày"),
                None, what=f"{both}", done=f"{d} {me(ctx)} {both} rồi nha")

    def run():
        ctx.call("habit_tracker.list_habits")
        for k in ks:
            ctx.call("habit_tracker.log", habit_id=st["habits"][k]["id"], date=day.strftime("%Y-%m-%d"))
    main.run = run
    compose(ctx, main, {"message": 4, "call": 2.5, "reminder": 1, "note": 0.5}, 0.45)


@template("habit_tracker", 0.4)
def r25_habit_streak(ctx: Ctx):
    st, picks = habits_state(ctx)
    ctx.install("habit_tracker", st)
    k = ctx.rng.randrange(len(picks))
    main = Part(ctx.pick(f"{me(ctx)} giữ thói quen {ctx.rng.choice(picks[k][1])} được mấy ngày liền rồi", f"coi chuỗi {ctx.rng.choice(picks[k][1])} của {me(ctx)} tới đâu rồi",
                         f"dạo này {me(ctx)} có bỏ bữa {ctx.rng.choice(picks[k][1])} nào không, xem lại giùm"), lambda: ctx.call("habit_tracker.list_habits"))
    compose(ctx, main, {"reminder": 2, "note": 1}, 0.3)
