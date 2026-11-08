"""Scenario templates of the round-4 held-out apps (lifemate/synth/v4_catalog.py, V4_HELDOUT): never trained, they make the
gate and evaluation set of notebook 06 (make_scenarios.py --set v4eval --eval).

Each app has single-app templates and hand-written multi-app scenarios. A hand-written scenario has its own history when the
request refers back to it (Ctx.past), and its request is written whole for each region (Ctx.say_as). Together they test the
habits that sft2 lacked on the apps held out of train:

1. read before writing when a parameter says where its values come from ("lấy từ ...");
2. take a search value from the profile ("gần nhà"), the history ("trạm đó") or a message ("chỗ Lan nhắn"), not a guess;
3. use what already exists (the charger kept, the order placed) instead of creating something new;
4. ask (sys.ask_missing_info, one parameter, last) when a read returns several candidates and the request does not pick one.

They follow the organisers' conventions measured on train (notes/round3_followups.md): an ID already in the history is not
read again (307 of 309), an ask names one parameter and ends the turn (217 of 217), several people or items get one call each,
and a condition that fails stops after the read.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from ..augment import fold
from . import Ctx, Skip, template
from .common import at, contact, make_ids, spoken_name
from .hard_v3 import _forecast, own
from .vi import WEEKDAYS, iso, say_day, say_int, say_money, say_time


def _ymd(d) -> str:
    return d.strftime("%Y-%m-%d")


def _hm(ctx: Ctx, dt) -> str:
    return say_time(dt.hour, dt.minute, ctx.rng)


def _street(ctx: Ctx) -> str:
    """The street of the user's home address without its number: "25 Láng Hạ, Đống Đa, Hà Nội" -> "Láng Hạ"."""
    first = str(ctx.profile.get("home_address") or "").split(",")[0].strip()
    words = [w for w in first.split() if not any(ch.isdigit() for ch in w) and w.lower() not in ("số", "ngõ", "hẻm", "kiệt")]
    if len(words) < 2:
        raise Skip("no street in the home address")
    return " ".join(words)


def _later(ctx: Ctx, days=(0, 1, 1, 2, 3), hours=(7, 8, 9, 17, 18, 19, 20), minutes=(0, 0, 30)):
    """A time in the future: a day offset from now, an hour and a minute."""
    for _ in range(20):
        day = ctx.now + timedelta(days=ctx.rng.choice(days))
        t = at(ctx, day, ctx.rng.choice(hours), ctx.rng.choice(minutes))
        if t > ctx.now + timedelta(minutes=45):
            return t
    raise Skip("no future time")


def _say_day(ctx: Ctx, day) -> str:
    """vi.say_day, but a weekday of next week is "thứ hai tuần sau" even when it is fewer than 7 days away."""
    delta = (day.date() - ctx.now.date()).days
    if 2 < delta < 7 and day.weekday() < ctx.now.weekday():
        return WEEKDAYS[day.weekday()] + ctx.rng.choice([" tuần sau", " tuần tới"])
    return say_day(ctx.now, day, ctx.rng)


def _when(ctx: Ctx, t) -> str:
    return f"{_hm(ctx, t)} {_say_day(ctx, t)}"


def _incoming_sms(ctx: Ctx, person: dict, text: str, minutes_ago: int = 50) -> None:
    """An incoming SMS from a contact, already in the inbox when the request is made."""
    ctx.require("contacts", "sms")
    box = ctx.state.setdefault("sms", {}).setdefault("messages", [])
    t = ctx.now - timedelta(minutes=minutes_ago)
    box.append({"id": f"msg_{ctx.rng.randint(300, 899)}", "contact_id": person["id"], "phone_number": person.get("phone"),
                "direction": "incoming", "time": iso(t), "content": text})


def _tell(ctx: Ctx, unique=True):
    """(contact, spoken name) of a contact that contacts.search finds once; contacts and sms are installed."""
    ctx.require("contacts", "sms")
    person, name = contact(ctx, unique)
    return person, spoken_name(name)


# =============================================================================================================
# ev_charging
# =============================================================================================================
EV_STATIONS = [("Trạm sạc Vincom Thảo Điền", "159 Xa lộ Hà Nội, Thảo Điền, Thủ Đức", "Vincom Thảo Điền"),
               ("Trạm sạc Aeon Bình Tân", "1 đường số 17A, Bình Tân", "Aeon Bình Tân"),
               ("Trạm sạc Big C Thăng Long", "222 Trần Duy Hưng, Cầu Giấy", "Big C Thăng Long"),
               ("Trạm sạc Times City", "458 Minh Khai, Hai Bà Trưng", "Times City"),
               ("Trạm sạc Royal City", "72 Nguyễn Trãi, Thanh Xuân", "Royal City"),
               ("Trạm sạc Lotte Mart Đà Nẵng", "6 Nại Nam, Hải Châu", "Lotte Mart Đà Nẵng"),
               ("Trạm sạc bến xe Miền Đông mới", "501 Hoàng Hữu Nam, Thủ Đức", "bến xe Miền Đông"),
               ("Trạm sạc Aeon Huế", "8 Võ Văn Kiệt, Huế", "Aeon Huế"),
               ("Trạm sạc Gigamall", "240 Phạm Văn Đồng, Thủ Đức", "Gigamall")]
EV_KINDS = [("CCS2", 60), ("CCS2", 150), ("Type 2", 11), ("Type 2", 22), ("CHAdeMO", 50)]


def ev_state(ctx: Ctx, stations=None, home=False, free=None, n_reserved=0):
    """Chargers at 3-5 stations (and one near home). `free`: {station spoken name: number of available chargers}."""
    picks = stations or ctx.rng.sample(EV_STATIONS, ctx.rng.randint(3, 5))
    picks = list(picks)
    if home:
        st = _street(ctx)
        picks.append((f"Trạm sạc {st}", ctx.profile.get("home_address"), st))
    rows = []
    for name, address, spoken in picks:
        n = ctx.rng.randint(2, 4)
        avail = (free or {}).get(spoken, ctx.rng.randint(0, n))
        for k in range(n):
            conn, kw = ctx.rng.choice(EV_KINDS)
            rows.append({"station": name, "address": address, "connector": conn, "power_kw": kw,
                         "price_per_kwh": ctx.rng.choice([3858, 3858, 4200, 4650]),
                         "status": "available" if k < avail else ctx.rng.choice(["in_use", "in_use", "offline"])})
    for i, r in zip(make_ids(ctx, ["chg", "tru", "ev"], len(rows)), rows):
        r["id"] = i
    sessions = []
    for k in range(n_reserved):
        c = next(r for r in rows if r["status"] == "available")
        c["status"] = "reserved"
        sessions.append({"id": f"evs_{k + 1:02d}", "charger_id": c["id"], "station": c["station"],
                         "start": iso(_later(ctx)), "status": "reserved"})
    return {"chargers": rows, "sessions": sessions}, picks


def _free_at(st, station):
    return [c for c in st["chargers"] if c["station"] == station and c["status"] == "available"]


def _ev_at(ctx: Ctx, n_free: int):
    """Chargers at 3-5 stations, `n_free` of them available at one station (returned with its name and spoken name)."""
    picks = ctx.rng.sample(EV_STATIONS, ctx.rng.randint(3, 5))
    name, _, spoken = picks[0]
    ctx.rng.shuffle(picks)
    st, picks = ev_state(ctx, stations=picks, free={spoken: n_free})
    if len(_free_at(st, name)) != n_free:
        raise Skip("station too small")
    return st, picks, name, spoken


@template("ev_charging", 1.4)
def ev_reserve(ctx: Ctx):
    """One free charger at the station said: find, then reserve it."""
    st, picks = ev_state(ctx)
    name, _, spoken = ctx.rng.choice(picks)
    free = _free_at(st, name)
    if not free:
        raise Skip("no free charger")
    crit = None
    if len(free) > 1:
        crit = ctx.rng.choice(["fast", "kind"])
        if crit == "fast":
            best = max(free, key=lambda c: c["power_kw"])
            if sum(c["power_kw"] == best["power_kw"] for c in free) > 1:
                raise Skip("tie")
        else:
            conn = ctx.rng.choice(sorted({c["connector"] for c in free}))
            match = [c for c in free if c["connector"] == conn]
            if len(match) != 1:
                raise Skip("not one charger of that kind")
            best = match[0]
    else:
        best = free[0]
    ctx.install("ev_charging", st)
    t = _later(ctx)
    which = {"fast": ctx.pick("trụ sạc nhanh nhất", "trụ nào sạc nhanh nhất", "trụ công suất lớn nhất"),
             "kind": f"trụ cổng {best['connector']}", None: ctx.pick("một trụ sạc", "một chỗ sạc", "trụ sạc")}[crit]
    ctx.say(ctx.pick(f"giữ {ctx.voice.please()} {which} ở {spoken} lúc {_when(ctx, t)}",
                     f"{_when(ctx, t)} {ctx.voice.me()} ghé {spoken} sạc xe, giữ trước {which}",
                     f"đặt chỗ {which} ở trạm {spoken} {_when(ctx, t)}"))
    ctx.call("ev_charging.find_chargers", near=spoken, connector=best["connector"] if crit == "kind" else None)
    ctx.call("ev_charging.reserve", charger_id=best["id"], start=iso(t))


@template("ev_charging", 0.8, "ask")
def ev_reserve_which(ctx: Ctx):
    """Several free chargers and nothing to choose by: find, then ask which one."""
    st, _picks, name, spoken = _ev_at(ctx, ctx.rng.choice([2, 3]))
    free = _free_at(st, name)
    if len({(c["connector"], c["power_kw"]) for c in free}) < 2:
        raise Skip("not several different free chargers")
    ctx.install("ev_charging", st)
    t = _later(ctx)
    ctx.say(ctx.pick(f"giữ {ctx.voice.please()} một trụ sạc ở {spoken} lúc {_when(ctx, t)}",
                     f"đặt trước chỗ sạc ở {spoken} {_when(ctx, t)}"))
    ctx.call("ev_charging.find_chargers", near=spoken)
    ctx.ask("ev_charging.reserve", "charger_id")


@template("ev_charging", 0.6, "ask")
def ev_reserve_when(ctx: Ctx):
    """One free charger but no time said: find, then ask for the start time."""
    st, _picks, _name, spoken = _ev_at(ctx, 1)
    ctx.install("ev_charging", st)
    ctx.say(ctx.pick(f"giữ {ctx.voice.please()} một trụ sạc ở {spoken}", f"đặt trước một chỗ sạc xe ở trạm {spoken}"))
    ctx.call("ev_charging.find_chargers", near=spoken)
    ctx.ask("ev_charging.reserve", "start")


@template("ev_charging", 1.0)
def ev_near_home(ctx: Ctx):
    """"Trạm gần nhà": the search value is the street of the home address; nothing free -> stop after the read."""
    st, picks = ev_state(ctx, home=True)
    street = _street(ctx)
    name = picks[-1][0]
    free = _free_at(st, name)
    ctx.install("ev_charging", st)
    t = _later(ctx, days=(0, 1))
    ctx.say_as({
        "north": [f"Trạm sạc gần nhà còn trụ nào trống không em, còn thì giữ cho anh một trụ lúc {_when(ctx, t)} nhé.",
                  f"Xem giúp chị trạm sạc gần nhà mình có trụ trống không, có thì đặt chỗ {_when(ctx, t)}, hết thì thôi."],
        "central": [f"Trạm sạc gần nhà mình còn trụ mô trống không em, còn thì giữ cho anh một trụ {_when(ctx, t)} nghe.",
                    f"Con coi giùm cô trạm sạc gần nhà có trống không, có thì giữ chỗ {_when(ctx, t)}, không thì thôi nghe."],
        "south": [f"Trạm sạc gần nhà còn trụ nào trống hông em, còn thì giữ dùm anh một trụ {_when(ctx, t)} nha.",
                  f"Coi dùm chị trạm sạc gần nhà có chỗ trống hông, có thì đặt {_when(ctx, t)}, hết thì thôi nghen."]})
    ctx.call("ev_charging.find_chargers", near=street)
    if len(free) == 1:
        ctx.call("ev_charging.reserve", charger_id=free[0]["id"], start=iso(t))
    elif free:  # several free chargers and nothing to choose by
        ctx.ask("ev_charging.reserve", "charger_id")


@template("ev_charging", 1.0)
def ev_charge_kept(ctx: Ctx):
    """History: a charger was reserved in an earlier turn; "cắm sạc ở trụ đó tới 80%" uses its ID without reading again."""
    st, picks = ev_state(ctx)
    name, _, spoken = ctx.rng.choice(picks)
    free = _free_at(st, name)
    if not free:
        raise Skip("no free charger")
    ctx.install("ev_charging", st)
    c = free[0]
    t = _later(ctx, days=(0,), hours=(ctx.now.hour + 1,) if ctx.now.hour < 22 else (23,))
    found = ctx.past(f"Giữ giúp mình một trụ sạc ở {spoken} lúc {_hm(ctx, t)} nhé.",
                     f"Đã giữ trụ {c['connector']} {c['power_kw']} kW ở {name} lúc {t.strftime('%H:%M')}.",
                     ("ev_charging.find_chargers", {"near": spoken}), ("ev_charging.reserve", {"charger_id": c["id"], "start": iso(t)}))
    if not found:
        raise Skip("history failed")
    pct = ctx.rng.choice([80, 90, 70])
    ctx.say_as({
        "north": [f"Anh tới nơi rồi, bắt đầu sạc ở trụ vừa giữ đi, sạc tới {say_int(pct, ctx.rng)} phần trăm thôi nhé.",
                  f"Ừ chị đến rồi, cắm sạc trụ đó giúp chị, đầy {pct}% là được."],
        "central": [f"Tới rồi em, cho sạc ở cái trụ hồi nãy giữ đó, tới {say_int(pct, ctx.rng)} phần trăm thôi nghe.",
                    f"Rứa bắt đầu sạc trụ đó đi con, {pct}% thì ngưng nghe."],
        "south": [f"Anh tới rồi nè, sạc ở cái trụ hồi nãy đi em, tới {say_int(pct, ctx.rng)} phần trăm thôi nha.",
                  f"Chị tới trạm rồi, cho sạc trụ đó dùm chị, {pct}% thôi nghen."]})
    ctx.call("ev_charging.start_charging", charger_id=c["id"], target_percent=pct)


@template("ev_charging", 1.0)
def ev_from_message(ctx: Ctx):
    """"Trạm mà Lan nhắn": the station is in an SMS, so the inbox is read first, then the search uses its name."""
    st, _picks, name, spoken = _ev_at(ctx, 1)
    free = _free_at(st, name)
    person, who = _tell(ctx)
    ctx.install("ev_charging", st)
    t = _later(ctx, days=(0, 1))
    _incoming_sms(ctx, person, ctx.pick(f"Anh ơi tối nay sạc xe ở trạm {spoken} nha, bên đó mới lắp thêm trụ",
                                        f"Trạm {spoken} còn trống nhiều lắm, qua đó sạc cho tiện"))
    ctx.say_as({
        "north": [f"Cái trạm sạc mà {who} nhắn tin ấy, giữ giúp anh một trụ lúc {_when(ctx, t)} nhé.",
                  f"Ờ trạm {who} vừa nhắn đấy, đặt chỗ sạc {_when(ctx, t)} cho chị."],
        "central": [f"Trạm sạc {who} nhắn hồi nãy đó, giữ giùm anh một trụ {_when(ctx, t)} nghe.",
                    f"Cái trạm mà {who} nhắn tin á, con đặt chỗ sạc {_when(ctx, t)} cho cô nghe."],
        "south": [f"Cái trạm sạc {who} mới nhắn đó, giữ dùm anh một trụ {_when(ctx, t)} nha.",
                  f"Trạm mà {who} nhắn hồi nãy á, đặt chỗ sạc {_when(ctx, t)} dùm chị nghen."]})
    ctx.call("sms.read_recent")
    ctx.call("ev_charging.find_chargers", near=spoken)
    ctx.call("ev_charging.reserve", charger_id=free[0]["id"], start=iso(t))


@template("ev_charging", 0.8)
def ev_replace_station(ctx: Ctx):
    """"Ở A, à thôi, ở B": the label follows the station said last."""
    st, picks, n2, s2 = _ev_at(ctx, 1)
    _n1, _, s1 = ctx.rng.choice([p for p in picks if p[0] != n2])
    free = _free_at(st, n2)
    ctx.install("ev_charging", st)
    t = _later(ctx)
    ctx.say_as({
        "north": [f"Giữ cho anh một trụ sạc ở {s1}, à thôi, ở {s2} cho gần, lúc {_when(ctx, t)} nhé.",
                  f"Ừm đặt chỗ sạc {_when(ctx, t)} ở {s1}... à không, {s2} đi em."],
        "central": [f"Giữ giùm anh trụ sạc ở {s1}, à mà thôi, ở {s2} đi cho gần, {_when(ctx, t)} nghe.",
                    f"Ờ đặt chỗ sạc ở {s1}, à nhầm, {s2}, {_when(ctx, t)} nghe con."],
        "south": [f"Giữ dùm anh một trụ ở {s1}, à thôi, {s2} cho gần, {_when(ctx, t)} nha.",
                  f"Đặt chỗ sạc ở {s1}... à lộn, ở {s2}, {_when(ctx, t)} nghen em."]}, "replace")
    ctx.call("ev_charging.find_chargers", near=s2)
    ctx.call("ev_charging.reserve", charger_id=free[0]["id"], start=iso(t))


@template("ev_charging", 0.8)
def ev_reserve_and_tell(ctx: Ctx):
    """Reserve, then tell a contact by SMS: two apps, the new one first."""
    st, _picks, name, spoken = _ev_at(ctx, 1)
    free = _free_at(st, name)
    person, who = _tell(ctx)
    ctx.install("ev_charging", st)
    t = _later(ctx, days=(0,), hours=tuple(h for h in (17, 18, 19, 20) if h > ctx.now.hour) or (21,))
    late = ctx.rng.choice([15, 30, 45])
    msg = f"anh tới trễ {late} phút"
    ctx.say_as({
        "north": [f"Giữ giúp anh một trụ sạc ở {spoken} lúc {_hm(ctx, t)}, rồi nhắn {who} là {msg} nhé.",
                  f"Đặt chỗ sạc {spoken} {_hm(ctx, t)} nhé em, xong nhắn tin cho {who} là {msg}."],
        "central": [f"Giữ giùm anh trụ sạc ở {spoken} {_hm(ctx, t)}, rồi nhắn {who} là {msg} nghe.",
                    f"Đặt chỗ sạc ở {spoken} lúc {_hm(ctx, t)}, xong nhắn cho {who} là {msg} nghe em."],
        "south": [f"Giữ dùm anh một trụ sạc ở {spoken} {_hm(ctx, t)}, rồi nhắn {who} là {msg} nha.",
                  f"Đặt chỗ sạc {spoken} lúc {_hm(ctx, t)} nghen, xong nhắn {who} là {msg}."]})
    ctx.call("ev_charging.find_chargers", near=spoken)
    ctx.call("ev_charging.reserve", charger_id=free[0]["id"], start=iso(t))
    ctx.call("contacts.search", query=who)
    ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("ev_charging", 0.7)
def ev_cancel(ctx: Ctx):
    """Cancel the reserved session: read the sessions, cancel it (two reserved and none named -> ask)."""
    n = ctx.rng.choice([1, 1, 2])
    st, picks = ev_state(ctx, free={p[2]: 2 for p in EV_STATIONS}, n_reserved=n)
    ctx.install("ev_charging", st)
    sessions = st["sessions"]
    if n == 2 and sessions[0]["station"] == sessions[1]["station"]:
        raise Skip("same station")
    named = n == 1 or ctx.chance(0.6)
    target = ctx.rng.choice(sessions)
    spoken = next(p[2] for p in picks if p[0] == target["station"])
    ctx.say(ctx.pick(f"huỷ chỗ sạc đã giữ ở {spoken}" if named else "huỷ cái chỗ sạc đã giữ",
                     f"không đi sạc ở {spoken} nữa, huỷ giữ chỗ đi" if named else "thôi khỏi sạc xe, huỷ chỗ đã giữ đi"))
    ctx.call("ev_charging.my_sessions")
    if n == 2 and not named:
        ctx.ask("ev_charging.cancel", "session_id")
        return
    ctx.call("ev_charging.cancel", session_id=target["id"])


# =============================================================================================================
# swimming_pool
# =============================================================================================================
POOLS = [("Hồ bơi Yết Kiêu", "2 Yết Kiêu, Hoàn Kiếm, Hà Nội", "Yết Kiêu"), ("Hồ bơi Phú Thọ", "1 Lữ Gia, Quận 11", "Phú Thọ"),
         ("Hồ bơi Lam Sơn", "Sân vận động Lam Sơn, Quận 1", "Lam Sơn"), ("Hồ bơi Kỳ Hòa", "16 Ba Tháng Hai, Quận 10", "Kỳ Hòa"),
         ("Hồ bơi Nguyễn Tri Phương", "Nguyễn Tri Phương, Hải Châu, Đà Nẵng", "Nguyễn Tri Phương"),
         ("Hồ bơi Thủy Tiên", "Võ Văn Ngân, Thủ Đức", "Thủy Tiên"), ("Hồ bơi Hoàng Mai", "Tam Trinh, Hoàng Mai, Hà Nội", "Hoàng Mai")]
KINDS = {"free_swim": ["bơi tự do", "ca bơi tự do"], "adult_class": ["lớp bơi người lớn", "lớp học bơi cho người lớn"],
         "kids_class": ["lớp bơi trẻ em", "lớp bơi cho con nít", "lớp học bơi của bé"]}


def pool_state(ctx: Ctx, n_book=0, sessions_left=None, book_days=None):
    """Sessions of 2-4 pools for a week; `n_book` of them booked (on a day `book_days` from now when given)."""
    pools = ctx.rng.sample(POOLS, ctx.rng.randint(2, 4))
    rows = []
    for name, address, _ in pools:
        for d in range(7):
            day = ctx.now + timedelta(days=d)
            plan = [("free_swim", 6, 0, 90), ("free_swim", 17, 30, 90), ("adult_class", 19, 0, 60)]
            if day.weekday() >= 5:
                plan.append(("kids_class", 8, 0, 60))
            else:
                plan.append(("kids_class", 17, 0, 60))
            for kind, h, m, mins in plan:
                start = at(ctx, day, h, m)
                rows.append({"pool": name, "address": address, "date": _ymd(day), "start": iso(start),
                             "end": iso(start + timedelta(minutes=mins)), "kind": kind,
                             "slots_left": ctx.rng.choice([0, 2, 5, 8, 12]),
                             "price": {"free_swim": 40000, "adult_class": 120000, "kids_class": 90000}[kind]})
    for i, r in zip(make_ids(ctx, ["ss", "ca", "swim"], len(rows)), rows):
        r["id"] = i
    bookings = []
    for k in range(n_book):
        open_ = [r for r in rows if r["slots_left"] > 0 and r["start"] > iso(ctx.now)
                 and (book_days is None or (datetime.fromisoformat(r["start"]).date() - ctx.now.date()).days in book_days)]
        if not open_:
            raise Skip("no session to book")
        s = ctx.rng.choice(open_)
        bookings.append({"id": f"swb_{k + 1:02d}", "session_id": s["id"], "pool": s["pool"], "start": s["start"], "people": 1,
                         "total": s["price"], "status": "booked"})
    membership = {"sessions_left": sessions_left if sessions_left is not None else ctx.rng.choice([0, 3, 8, 15]),
                  "expires": _ymd(ctx.now + timedelta(days=ctx.rng.choice([20, 45, 90])))}
    return {"sessions": rows, "bookings": bookings, "membership": membership}, pools


def _session_at(st, pool, start):
    return next((s for s in st["sessions"] if s["pool"] == pool and s["start"] == start), None)


@template("swimming_pool", 1.4)
def pool_book(ctx: Ctx):
    st, pools = pool_state(ctx)
    name, _, spoken = ctx.rng.choice(pools)
    people = ctx.rng.choice([1, 1, 2, 3])
    cands = [s for s in st["sessions"] if s["pool"] == name and s["slots_left"] >= people and s["start"] > iso(ctx.now + timedelta(hours=2))]
    if not cands:
        raise Skip("no session")
    s = ctx.rng.choice(cands)
    ctx.install("swimming_pool", st)
    t = datetime.fromisoformat(s["start"])
    who = {1: "", 2: ctx.pick(" cho hai mẹ con", " cho hai người", " cho hai bố con"), 3: ctx.pick(" cho ba người", " cho cả nhà ba người")}[people]
    kind_said = ctx.chance(0.6)
    kind = ctx.rng.choice(KINDS[s["kind"]]) if kind_said else "ca bơi"
    same = [x for x in st["sessions"] if x["pool"] == name and x["start"] == s["start"]]
    if len(same) > 1 and not kind_said:
        raise Skip("two sessions at that time")
    ctx.say(ctx.pick(f"đặt {kind} {_hm(ctx, t)} {_say_day(ctx, t)} ở hồ bơi {spoken}{who}",
                     f"{_say_day(ctx, t)} {ctx.voice.me()} đi bơi ở {spoken}, giữ chỗ {kind} lúc {_hm(ctx, t)}{who}"))
    ctx.call("swimming_pool.list_sessions", pool=spoken, date=_ymd(t), kind=s["kind"] if kind_said else None)
    ctx.call("swimming_pool.book", session_id=s["id"], people=people if people > 1 else None)


@template("swimming_pool", 0.7, "ask")
def pool_book_which(ctx: Ctx):
    """A day and a pool but no time: several sessions -> ask which."""
    st, pools = pool_state(ctx)
    _name, _, spoken = ctx.rng.choice(pools)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3]))
    ctx.install("swimming_pool", st)
    ctx.say(ctx.pick(f"đặt {ctx.voice.please()} một ca bơi ở {spoken} {_say_day(ctx, day)}",
                     f"{_say_day(ctx, day)} {ctx.voice.me()} muốn đi bơi ở hồ {spoken}, đặt chỗ đi"))
    ctx.call("swimming_pool.list_sessions", pool=spoken, date=_ymd(day))
    ctx.ask("swimming_pool.book", "session_id")


@template("swimming_pool", 0.9)
def pool_book_from_history(ctx: Ctx):
    """History: the sessions were listed in an earlier turn; "lấy ca năm rưỡi đó" books it without reading again."""
    st, pools = pool_state(ctx)
    name, _, spoken = ctx.rng.choice(pools)
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1])) if ctx.now.hour < 15 else ctx.now + timedelta(days=1)
    s = _session_at(st, name, iso(at(ctx, day, 17, 30)))
    if s is None or s["slots_left"] < 2:
        raise Skip("no 17:30 session")
    ctx.install("swimming_pool", st)
    d = _say_day(ctx, day)
    ctx.past(f"{d.capitalize()} hồ bơi {spoken} có những ca nào?",
             f"{d.capitalize()} hồ bơi {spoken} có ca bơi tự do 6:00 và 17:30, lớp người lớn 19:00 và lớp trẻ em.",
             ("swimming_pool.list_sessions", {"pool": spoken, "date": _ymd(day)}))
    ctx.say_as({
        "north": ["Ừ lấy ca năm rưỡi chiều đó cho anh với thằng Bi nhé.", "Thế đặt ca 5 rưỡi chiều cho hai mẹ con chị nhé."],
        "central": ["Rứa lấy ca năm rưỡi chiều đó cho tui với thằng Bi nghe.", "Ừ đặt ca năm giờ rưỡi đó cho hai mạ con nghe."],
        "south": ["Ừ lấy ca năm rưỡi chiều đó cho tui với thằng Bi nha.", "Vậy đặt ca năm giờ rưỡi đó cho hai mẹ con chị nghen."]})
    ctx.call("swimming_pool.book", session_id=s["id"], people=2)


@template("swimming_pool", 0.8)
def pool_rain_cancel(ctx: Ctx):
    """"Mai mưa thì huỷ ca bơi": weather first; rain -> read the bookings and cancel; no rain -> stop."""
    st, _pools = pool_state(ctx, n_book=1, book_days=(1, 2))
    b = st["bookings"][0]
    t = datetime.fromisoformat(b["start"])
    ctx.install("swimming_pool", st)
    rain = ctx.chance(0.5)
    _forecast(ctx, own(ctx, "weather"), t, rain)
    d = _say_day(ctx, t)
    ctx.say_as({
        "north": [f"{d.capitalize()} mà mưa thì huỷ ca bơi đã đặt giúp anh nhé, không mưa thì thôi.",
                  f"Xem {d} có mưa không, mưa thì huỷ ca bơi của chị đi."],
        "central": [f"{d.capitalize()} mưa thì huỷ ca bơi đã đặt giùm anh nghe, không mưa thì thôi.",
                    f"Coi {d} có mưa không con, mưa thì huỷ ca bơi của cô nghe."],
        "south": [f"{d.capitalize()} mà mưa thì huỷ ca bơi đã đặt dùm anh nha, hông mưa thì thôi.",
                  f"Coi {d} có mưa hông em, mưa thì huỷ ca bơi của chị nghen."]})
    ctx.call("weather.get_forecast", date=_ymd(t))
    if rain:
        ctx.call("swimming_pool.my_bookings")
        ctx.call("swimming_pool.cancel_booking", booking_id=b["id"])


@template("swimming_pool", 0.5, "none")
def pool_membership(ctx: Ctx):
    st, _ = pool_state(ctx)
    ctx.install("swimming_pool", st)
    ctx.say(ctx.pick("thẻ bơi của " + ctx.voice.me() + " còn mấy buổi", "thẻ bơi còn bao nhiêu buổi, hết hạn khi nào"))
    ctx.call("swimming_pool.get_membership")


@template("swimming_pool", 0.7)
def pool_book_drop_message(ctx: Ctx):
    """"... rồi nhắn cho X ... à thôi khỏi nhắn": only the booking is made."""
    st, pools = pool_state(ctx)
    name, _, spoken = ctx.rng.choice(pools)
    day = ctx.now + timedelta(days=1)
    s = _session_at(st, name, iso(at(ctx, day, 6, 0)))
    if s is None or s["slots_left"] < 1:
        raise Skip("no 6:00 session")
    _person, who = _tell(ctx)
    ctx.install("swimming_pool", st)
    ctx.say_as({
        "north": [f"Đặt giúp anh ca bơi sáu giờ sáng mai ở {spoken}, rồi nhắn {who} là mai đi bơi chung... à thôi khỏi nhắn, để anh gọi.",
                  f"Giữ cho chị ca 6 giờ sáng mai ở hồ {spoken}, xong nhắn {who}, à mà thôi, khỏi nhắn."],
        "central": [f"Đặt giùm anh ca bơi sáu giờ sáng mai ở {spoken}, rồi nhắn {who}... à thôi, khỏi nhắn, để anh gọi.",
                    f"Giữ cho cô ca sáu giờ sáng mai ở hồ {spoken} nghe, nhắn {who} luôn, à mà thôi khỏi."],
        "south": [f"Đặt dùm anh ca bơi sáu giờ sáng mai ở {spoken}, rồi nhắn {who}... à thôi khỏi nhắn, để anh gọi.",
                  f"Giữ cho chị ca sáu giờ sáng mai ở hồ {spoken} nha, nhắn {who} luôn, à mà thôi khỏi nghen."]}, "drop")
    ctx.call("swimming_pool.list_sessions", pool=spoken, date=_ymd(day))
    ctx.call("swimming_pool.book", session_id=s["id"])


# =============================================================================================================
# water_purifier
# =============================================================================================================
WP_ROOMS = [("bếp", "ở bếp"), ("phòng khách", "phòng khách"), ("văn phòng", "ở văn phòng"), ("tầng hai", "trên tầng hai")]
WP_BRANDS = ["Karofi", "Kangaroo", "Sunhouse", "Mutosi", "Hòa Phát"]
WP_FILTERS = [["Lõi PP 5 micron", "Lõi than hoạt tính", "Lõi RO", "Lõi khoáng đá"],
              ["Lõi PP", "Lõi than GAC", "Màng RO", "Lõi T33"],
              ["Lõi PP", "Lõi Carbon", "Lõi RO", "Lõi Nano Silver", "Lõi Hydrogen"]]
# How people name a cartridge: the first words that set it apart ("lõi than", "màng RO").
WP_SAID = {"Lõi PP 5 micron": "lõi PP", "Lõi PP": "lõi PP", "Lõi than hoạt tính": "lõi than", "Lõi than GAC": "lõi than",
           "Lõi RO": "lõi RO", "Màng RO": "màng RO", "Lõi khoáng đá": "lõi khoáng", "Lõi T33": "lõi T33", "Lõi Carbon": "lõi carbon",
           "Lõi Nano Silver": "lõi nano bạc", "Lõi Hydrogen": "lõi hydrogen"}


def wp_state(ctx: Ctx, n=1, mode=None, low=None):
    """`n` purifiers in different rooms. `low`: how many cartridges of the first one are under 20% (random when None)."""
    rooms = ctx.rng.sample(WP_ROOMS, n)
    ids = make_ids(ctx, ["wp", "purifier", "may"], n)
    devices = []
    for k, (i, (room, _)) in enumerate(zip(ids, rooms)):
        names = ctx.rng.choice(WP_FILTERS)
        n_low = (low if low is not None else ctx.rng.choice([0, 1, 2])) if k == 0 else ctx.rng.choice([0, 1])
        lows = set(ctx.rng.sample(range(len(names)), n_low))
        filters = [{"name": f, "life_percent": ctx.rng.choice([3, 8, 12, 15]) if j in lows else ctx.rng.choice([35, 48, 60, 72, 90])}
                   for j, f in enumerate(names)]
        devices.append({"id": i, "name": f"Máy lọc nước {ctx.rng.choice(WP_BRANDS)} {room}", "room": room,
                        "mode": mode or ctx.rng.choice(["normal", "normal", "cold", "eco"]), "hot_temp": ctx.rng.choice([60, 75, 85]),
                        "child_lock": ctx.chance(0.5), "filters": filters})
    return {"devices": devices, "requests": []}, rooms


def _wp_where(ctx: Ctx, rooms, k, n):
    """How the user names purifier k: by its room when there are several, often nothing when there is one."""
    if n == 1 and ctx.chance(0.7):
        return ""
    return " " + rooms[k][1]


@template("water_purifier", 1.2)
def wp_hot(ctx: Ctx):
    """"Bật nước nóng 85 độ" / "chuyển sang chế độ tiết kiệm": read the purifiers, then set the one named."""
    n = ctx.rng.choice([1, 1, 2])
    st, rooms = wp_state(ctx, n)
    k = ctx.rng.randrange(n)
    d = st["devices"][k]
    case = ctx.rng.choice(["hot", "hot", "temp", "mode"])
    if case == "temp":
        d["mode"] = "hot"
    ctx.install("water_purifier", st)
    where = _wp_where(ctx, rooms, k, n)
    if case == "temp":
        temp = ctx.rng.choice([t for t in (70, 80, 90, 95) if t != d["hot_temp"]])
        ctx.say(ctx.pick(f"chỉnh nước nóng máy lọc{where} lên {say_int(temp, ctx.rng)} độ",
                         f"cho nước nóng của máy lọc nước{where} {say_int(temp, ctx.rng)} độ thôi"))
        ctx.call("water_purifier.get_status")
        ctx.call("water_purifier.set_mode", device_id=d["id"], hot_temp=temp)
        return
    if case == "hot":
        temp = ctx.rng.choice([70, 80, 85, 90, 95])
        ctx.say(ctx.pick(f"bật nước nóng máy lọc nước{where} {say_int(temp, ctx.rng)} độ",
                         f"máy lọc nước{where} cho ra nước nóng {say_int(temp, ctx.rng)} độ để pha trà",
                         f"chuyển máy lọc{where} sang nước nóng, {say_int(temp, ctx.rng)} độ"))
        ctx.call("water_purifier.get_status")
        ctx.call("water_purifier.set_mode", device_id=d["id"], mode="hot", hot_temp=temp)
        return
    mode, words = ctx.rng.choice([m for m in [("eco", ["chế độ tiết kiệm điện", "chế độ tiết kiệm"]),
                                                ("cold", ["nước lạnh", "chế độ lạnh"]), ("normal", ["chế độ thường", "nước thường"])]
                                  if m[0] != d["mode"]])
    ctx.say(ctx.pick(f"chuyển máy lọc nước{where} sang {ctx.rng.choice(words)}", f"để máy lọc{where} {ctx.rng.choice(words)}"))
    ctx.call("water_purifier.get_status")
    ctx.call("water_purifier.set_mode", device_id=d["id"], mode=mode)


@template("water_purifier", 0.5, "ask")
def wp_which(ctx: Ctx):
    """Two purifiers and the request names neither: read, then ask which one."""
    st, _rooms = wp_state(ctx, 2)
    ctx.install("water_purifier", st)
    ctx.say(ctx.pick("bật nước nóng máy lọc nước", "chuyển máy lọc nước sang chế độ tiết kiệm", "bật khoá trẻ em máy lọc nước"))
    ctx.call("water_purifier.get_status")
    ctx.ask("water_purifier.set_child_lock" if "khoá" in ctx.text else "water_purifier.set_mode", "device_id")


@template("water_purifier", 0.8)
def wp_child_lock(ctx: Ctx):
    n = ctx.rng.choice([1, 1, 2])
    st, rooms = wp_state(ctx, n)
    k = ctx.rng.randrange(n)
    d = st["devices"][k]
    on = not d["child_lock"]
    ctx.install("water_purifier", st)
    where = _wp_where(ctx, rooms, k, n)
    if on:
        ctx.say(ctx.pick(f"bật khoá trẻ em máy lọc nước{where}", f"khoá vòi nóng máy lọc{where} lại kẻo bé nghịch",
                         f"nhà có con nít, khoá vòi nước nóng của máy lọc{where}"))
    else:
        ctx.say(ctx.pick(f"tắt khoá trẻ em máy lọc nước{where}", f"mở khoá vòi nóng máy lọc{where}"))
    ctx.call("water_purifier.get_status")
    ctx.call("water_purifier.set_child_lock", device_id=d["id"], enabled=on)


@template("water_purifier", 1.0)
def wp_filter_named(ctx: Ctx):
    """"Hẹn thợ thay lõi PP với lõi than": the cartridge names in the call are the device's own, read first."""
    st, _rooms = wp_state(ctx, 1)
    d = st["devices"][0]
    picked = sorted(ctx.rng.sample(range(len(d["filters"])), ctx.rng.choice([1, 1, 2])))
    names = [d["filters"][j]["name"] for j in picked]
    said = " với ".join(WP_SAID[n] for n in names)
    ctx.install("water_purifier", st)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 4, 5]))
    dword = _say_day(ctx, day)
    ctx.say(ctx.pick(f"hẹn thợ thay {said} cho máy lọc nước {dword}", f"{dword} gọi thợ qua thay {said} máy lọc nước",
                     f"đặt lịch thay {said} {dword}"))
    ctx.call("water_purifier.get_status")
    ctx.call("water_purifier.request_filter_change", device_id=d["id"], filters=names, date=_ymd(day))


@template("water_purifier", 1.0)
def wp_filter_low(ctx: Ctx):
    """"Lõi nào sắp hết thì hẹn thay": read; the cartridges under 20% by name, or stop when none is."""
    st, _ = wp_state(ctx, 1, low=ctx.rng.choice([0, 1, 1, 2]))
    d = st["devices"][0]
    low = [f["name"] for f in d["filters"] if f["life_percent"] < 20]
    ctx.install("water_purifier", st)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 6]))
    dword = _say_day(ctx, day)
    ctx.say_as({
        "north": [f"Xem máy lọc nước có lõi nào sắp hết chưa, dưới 20% thì hẹn thợ thay {dword} nhé, không có thì thôi.",
                  f"Kiểm tra lõi lọc nước giúp anh, lõi nào còn dưới hai mươi phần trăm thì đặt lịch thay {dword}."],
        "central": [f"Coi máy lọc nước có lõi mô sắp hết chưa, dưới 20% thì hẹn thợ thay {dword} nghe, không thì thôi.",
                    f"Con kiểm tra lõi lọc giùm cô, lõi nào dưới hai mươi phần trăm thì đặt thay {dword} nghe."],
        "south": [f"Coi máy lọc nước có lõi nào sắp hết chưa, dưới 20% thì hẹn thợ thay {dword} nha, hông có thì thôi.",
                  f"Kiểm tra lõi lọc dùm chị, lõi nào còn dưới hai chục phần trăm thì đặt lịch thay {dword} nghen."]})
    ctx.call("water_purifier.get_status")
    if low:
        ctx.call("water_purifier.request_filter_change", device_id=d["id"], filters=low, date=_ymd(day))


@template("water_purifier", 0.7)
def wp_guest_kid(ctx: Ctx):
    """Two apps: lock the hot tap, then tell the guest by SMS that the kids can come."""
    st, _ = wp_state(ctx, 1)
    d = st["devices"][0]
    d["child_lock"] = False
    person, who = _tell(ctx)
    ctx.install("water_purifier", st)
    msg = ctx.pick("cứ dắt bé qua chơi nhé", "cứ cho tụi nhỏ qua chơi")
    ctx.say_as({
        "north": [f"Chiều nay có khách dắt con nhỏ sang, bật khoá trẻ em máy lọc nước, rồi nhắn {who} là {msg}.",
                  f"Khoá vòi nóng máy lọc nước lại giúp chị, xong nhắn tin cho {who} là {msg}."],
        "central": [f"Chiều ni có khách dắt con nít qua, bật khoá trẻ em máy lọc nước, rồi nhắn {who} là {msg} nghe.",
                    f"Khoá vòi nóng máy lọc giùm cô, xong nhắn {who} là {msg} nghe con."],
        "south": [f"Chiều nay có khách dẫn con nít qua, bật khoá trẻ em máy lọc nước, rồi nhắn {who} là {msg} nha.",
                  f"Khoá vòi nóng máy lọc dùm chị, xong nhắn {who} là {msg} nghen."]})
    ctx.call("water_purifier.get_status")
    ctx.call("water_purifier.set_child_lock", device_id=d["id"], enabled=True)
    ctx.call("contacts.search", query=who)
    ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("water_purifier", 0.6)
def wp_temp_repair(ctx: Ctx):
    """"75 độ, à không, 85 độ": the label takes the value said last."""
    st, _ = wp_state(ctx, 1)
    d = st["devices"][0]
    ctx.install("water_purifier", st)
    a, b = ctx.rng.sample([60, 70, 75, 80, 85, 90, 95], 2)
    sa, sb = say_int(a, ctx.rng), say_int(b, ctx.rng)
    ctx.say_as({
        "north": [f"Bật nước nóng máy lọc {sa} độ, à không, {sb} độ nhé.", f"Ừm cho máy lọc nước ra nước nóng... {sa}, à nhầm, {sb} độ."],
        "central": [f"Bật nước nóng máy lọc {sa} độ, à không, {sb} độ nghe.", f"Cho máy lọc ra nước nóng {sa} độ, à lộn, {sb} độ nghe con."],
        "south": [f"Bật nước nóng máy lọc {sa} độ, à hông, {sb} độ nha.", f"Ờ cho máy lọc nước ra nước nóng {sa}... à lộn, {sb} độ nghen."]},
        "repair")
    ctx.call("water_purifier.get_status")
    ctx.call("water_purifier.set_mode", device_id=d["id"], mode="hot", hot_temp=b)


@template("water_purifier", 0.6)
def wp_filter_from_history(ctx: Ctx):
    """History: the cartridges were read in an earlier turn; "thay cái lõi đó" uses the device ID without reading again."""
    st, _ = wp_state(ctx, 1, low=1)
    d = st["devices"][0]
    ctx.install("water_purifier", st)
    f = next(x for x in d["filters"] if x["life_percent"] < 20)
    others = ", ".join(f"{x['name']} {x['life_percent']}%" for x in d["filters"] if x is not f)
    ctx.past(ctx.pick("Máy lọc nước nhà mình lõi nào sắp hết rồi em?", "Kiểm tra giúp anh lõi lọc của máy lọc nước."),
             f"{f['name']} chỉ còn {f['life_percent']}%, nên thay sớm; các lõi khác: {others}.", ("water_purifier.get_status", {}))
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 5]))
    dword = _say_day(ctx, day)
    ctx.say_as({
        "north": [f"Ừ thế hẹn thợ thay cái lõi đó {dword} nhé.", f"Vậy đặt lịch thay lõi đấy {dword} cho anh."],
        "central": [f"Rứa hẹn thợ thay cái lõi đó {dword} nghe.", f"Ừ đặt lịch thay lõi đó {dword} giùm cô."],
        "south": [f"Vậy hẹn thợ thay cái lõi đó {dword} nha.", f"Ừ đặt lịch thay lõi đó {dword} dùm chị nghen."]})
    ctx.call("water_purifier.request_filter_change", device_id=d["id"], filters=[f["name"]], date=_ymd(day))


@template("water_purifier", 0.3, "none")
def wp_status(ctx: Ctx):
    st, _ = wp_state(ctx, 1)
    ctx.install("water_purifier", st)
    ctx.say_as({"north": ["Lõi lọc nước còn bao nhiêu phần trăm thế em?", "Máy lọc nước đang để chế độ gì nhỉ?",
                          "Máy lọc nước nhà mình đã cần thay lõi chưa?"],
                "central": ["Lõi lọc nước còn bao nhiêu phần trăm rứa em?", "Máy lọc nước đang để chế độ chi rứa?"],
                "south": ["Lõi lọc nước còn bao nhiêu phần trăm vậy em?", "Máy lọc nước đang để chế độ gì vậy ta?",
                          "Máy lọc nước cần thay lõi chưa em?"]})
    ctx.call("water_purifier.get_status")


# =============================================================================================================
# aquarium
# =============================================================================================================
TANKS = [("Bể cá vàng", "bể cá vàng"), ("Bể thủy sinh", "bể thủy sinh"), ("Bể cá rồng", "bể cá rồng"),
         ("Bể cá bảy màu", "bể cá bảy màu"), ("Bể cá koi mini", "bể cá koi"), ("Bể cá betta", "bể cá betta")]
TANK_ROOMS = ["phòng khách", "phòng làm việc", "phòng ngủ", "sảnh"]


def aq_state(ctx: Ctx, n=1, portions=None):
    tanks = ctx.rng.sample(TANKS, n)
    rooms = ctx.rng.sample(TANK_ROOMS, n)
    ids = make_ids(ctx, ["tank", "be", "aq"], n)
    rows = []
    for i, (name, _), room in zip(ids, tanks, rooms):
        target = ctx.rng.choice([25, 26, 27, 28])
        times = ctx.rng.choice([["07:00", "18:00"], ["08:00"], ["06:30", "12:00", "18:30"], ["07:30", "17:30"]])
        rows.append({"id": i, "name": name, "room": room, "temperature": target + ctx.rng.choice([-2, -1, 0, 0, 1]),
                     "target_temp": target, "light": ctx.rng.choice(["on", "off"]),
                     "feeder": {"portions_left": portions if portions is not None else ctx.rng.choice([4, 9, 15, 22]),
                                "times": list(times)}})
    return {"tanks": rows}, [t[1] for t in tanks]


def _tank(ctx: Ctx, said, k, n):
    return said[k] if n > 1 or ctx.chance(0.5) else ctx.pick("bể cá", "bể")


def _hhmm(h, m=0):
    return f"{h:02d}:{m:02d}"


@template("aquarium", 1.0)
def aq_feed(ctx: Ctx):
    n = ctx.rng.choice([1, 1, 2])
    st, said = aq_state(ctx, n)
    k = ctx.rng.randrange(n)
    t = st["tanks"][k]
    ctx.install("aquarium", st)
    portions = ctx.rng.choice([None, None, 2, 3])
    tank = _tank(ctx, said, k, n)
    how = "" if portions is None else f" {say_int(portions, ctx.rng, 0.8)} phần"
    ctx.say(ctx.pick(f"cho cá ở {tank} ăn{how}", f"cho {tank} ăn{how} đi", f"bấm máy cho cá ăn ở {tank}{how}"))
    ctx.call("aquarium.get_status")
    ctx.call("aquarium.feed_now", tank_id=t["id"], portions=portions)


@template("aquarium", 0.7)
def aq_feed_or_remind(ctx: Ctx):
    """"Cho cá ăn, máy hết thức ăn thì nhắc mua": read; feed when there is food left, otherwise only the reminder."""
    empty = ctx.chance(0.5)
    st, _said = aq_state(ctx, 1, portions=0 if empty else ctx.rng.choice([3, 8, 14]))
    t = st["tanks"][0]
    ctx.require("reminders")
    ctx.install("aquarium", st)
    r = _later(ctx, days=(0, 1), hours=(17, 18, 19, 20), minutes=(0, 0, 30))
    w = _when(ctx, r)
    ctx.say_as({
        "north": [f"Cho cá ăn đi em, máy cho ăn mà hết thức ăn thì nhắc anh mua thức ăn cá lúc {w} nhé.",
                  f"Bấm cho cá ăn đi, nếu máy hết thức ăn rồi thì {w} nhắc chị đi mua thức ăn cá."],
        "central": [f"Cho cá ăn đi con, máy hết đồ ăn thì nhắc cô mua thức ăn cá lúc {w} nghe.",
                    f"Cho cá ăn giùm anh, máy mà hết thức ăn thì {w} nhắc anh mua nghe."],
        "south": [f"Cho cá ăn đi em, máy hết thức ăn thì nhắc anh mua thức ăn cá lúc {w} nha.",
                  f"Cho cá ăn dùm chị, máy mà hết đồ ăn rồi thì {w} nhắc chị đi mua thức ăn cá nghen."]})
    ctx.call("aquarium.get_status")
    if empty:
        ctx.call("reminders.create", content="mua thức ăn cá", time=iso(r))
    else:
        ctx.call("aquarium.feed_now", tank_id=t["id"])


@template("aquarium", 0.8)
def aq_light(ctx: Ctx):
    n = ctx.rng.choice([1, 2])
    st, said = aq_state(ctx, n)
    k = ctx.rng.randrange(n)
    t = st["tanks"][k]
    power = "off" if t["light"] == "on" else "on"
    ctx.install("aquarium", st)
    tank = _tank(ctx, said, k, n)
    if power == "on":
        ctx.say(ctx.pick(f"bật đèn {tank}", f"mở đèn {tank} lên", f"bật đèn {tank} cho cây thủy sinh quang hợp"))
    else:
        ctx.say(ctx.pick(f"tắt đèn {tank}", f"tắt cái đèn {tank} đi cho cá ngủ", f"đèn {tank} tắt giùm"))
    ctx.call("aquarium.get_status")
    ctx.call("aquarium.set_light", tank_id=t["id"], power=power)


@template("aquarium", 0.8)
def aq_temperature(ctx: Ctx):
    """Set the water temperature; or, as a condition on the current one, set it only when it is too low."""
    n = ctx.rng.choice([1, 1, 2])
    st, said = aq_state(ctx, n)
    k = ctx.rng.randrange(n)
    t = st["tanks"][k]
    ctx.install("aquarium", st)
    tank = _tank(ctx, said, k, n)
    if ctx.chance(0.5):
        want = ctx.rng.choice([x for x in (24, 25, 26, 27, 28, 29) if x != t["target_temp"]])
        ctx.say(ctx.pick(f"chỉnh nhiệt độ nước {tank} lên {say_int(want, ctx.rng)} độ" if want > t["target_temp"]
                         else f"hạ nhiệt độ nước {tank} xuống {say_int(want, ctx.rng)} độ",
                         f"để nước {tank} {say_int(want, ctx.rng)} độ"))
        ctx.call("aquarium.get_status")
        ctx.call("aquarium.set_temperature", tank_id=t["id"], target_temp=want)
        return
    limit = ctx.rng.choice([24, 25, 26])
    want = limit + ctx.rng.choice([1, 2])
    ctx.say_as({
        "north": [f"Nước {tank} mà dưới {limit} độ thì chỉnh lên {want} độ nhé, không thì thôi.",
                  f"Xem nước {tank} bao nhiêu độ, thấp hơn {limit} thì để {want} độ cho cá."],
        "central": [f"Nước {tank} mà dưới {limit} độ thì chỉnh lên {want} độ nghe, không thì thôi.",
                    f"Coi nước {tank} bao nhiêu độ, thấp hơn {limit} thì để {want} độ nghe con."],
        "south": [f"Nước {tank} mà dưới {limit} độ thì chỉnh lên {want} độ nha, hông thì thôi.",
                  f"Coi nước {tank} nhiêu độ, thấp hơn {limit} thì để {want} độ dùm chị nghen."]})
    ctx.call("aquarium.get_status")
    if t["temperature"] < limit:
        ctx.call("aquarium.set_temperature", tank_id=t["id"], target_temp=want)


@template("aquarium", 0.9)
def aq_feeding_times(ctx: Ctx):
    """New feeding times; "thêm một cữ" keeps the old times, read first, because the call replaces the whole schedule."""
    st, said = aq_state(ctx, 1)
    t = st["tanks"][0]
    ctx.install("aquarium", st)
    tank = _tank(ctx, said, 0, 1)
    if ctx.chance(0.5):
        times = sorted(ctx.rng.sample([(7, 0), (8, 0), (12, 0), (17, 0), (18, 0), (19, 30)], ctx.rng.choice([1, 2, 2, 3])))
        spoken = " với ".join(say_time(h, m, ctx.rng) for h, m in times)
        ctx.say(ctx.pick(f"cài máy cho cá ăn ở {tank} lúc {spoken} mỗi ngày", f"đặt giờ cho cá ăn tự động {spoken}",
                         f"đổi lịch cho cá ăn thành {spoken}"))
        ctx.call("aquarium.get_status")
        ctx.call("aquarium.set_feeding_times", tank_id=t["id"], times=[_hhmm(h, m) for h, m in times])
        return
    old = t["feeder"]["times"]
    h, m = ctx.rng.choice([x for x in [(12, 0), (15, 0), (21, 0), (10, 30)] if _hhmm(*x) not in old])
    ctx.say(ctx.pick(f"thêm một cữ cho cá ăn lúc {say_time(h, m, ctx.rng)}, mấy giờ cũ giữ nguyên",
                     f"cho cá ăn thêm một bữa {say_time(h, m, ctx.rng)} mỗi ngày nữa"))
    ctx.call("aquarium.get_status")
    ctx.call("aquarium.set_feeding_times", tank_id=t["id"], times=sorted(old + [_hhmm(h, m)]))


@template("aquarium", 0.6)
def aq_trip(ctx: Ctx):
    """Away for a few days: one feeding time, light off, then ask a neighbour by SMS to look in."""
    st, _said = aq_state(ctx, 1)
    t = st["tanks"][0]
    t["light"] = "on"
    person, who = _tell(ctx)
    ctx.install("aquarium", st)
    h = ctx.rng.choice([7, 8, 9])
    msg = ctx.pick("mấy hôm tới nhờ ghé xem bể cá giúp", "nhờ qua coi bể cá giùm mấy bữa")
    days = ctx.pick("ba ngày", "bốn ngày", "cả tuần")
    ctx.say_as({
        "north": [f"Mai cả nhà đi vắng {days}, em cài máy cho cá ăn mỗi ngày một lần lúc {h} giờ sáng, tắt đèn bể, rồi nhắn {who} là {msg} nhé.",
                  f"Nhà đi du lịch {days} đấy, cho cá ăn lúc {h} giờ sáng thôi, tắt đèn bể cá đi, xong nhắn tin cho {who} là {msg}."],
        "central": [f"Mai cả nhà đi vắng {days}, cài máy cho cá ăn ngày một lần lúc {h} giờ sáng, tắt đèn bể, rồi nhắn {who} là {msg} nghe.",
                    f"Nhà đi chơi {days}, cho cá ăn {h} giờ sáng thôi, tắt đèn bể, xong nhắn {who} là {msg} nghe con."],
        "south": [f"Mai cả nhà đi vắng {days}, cài máy cho cá ăn ngày một lần lúc {h} giờ sáng, tắt đèn bể, rồi nhắn {who} là {msg} nha.",
                  f"Nhà đi chơi {days} á, cho cá ăn {h} giờ sáng thôi, tắt đèn bể luôn, xong nhắn {who} là {msg} nghen."]})
    ctx.call("aquarium.get_status")
    ctx.call("aquarium.set_feeding_times", tank_id=t["id"], times=[_hhmm(h)])
    ctx.call("aquarium.set_light", tank_id=t["id"], power="off")
    ctx.call("contacts.search", query=who)
    ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("aquarium", 0.5, "ask")
def aq_which(ctx: Ctx):
    """Two tanks and the request names neither: read, then ask which tank."""
    st, _said = aq_state(ctx, 2)
    ctx.install("aquarium", st)
    temp = ctx.rng.choice([25, 26, 27, 28])
    if ctx.chance(0.5):
        ctx.say(ctx.pick(f"chỉnh nhiệt độ bể cá lên {say_int(temp, ctx.rng)} độ", f"để nước bể cá {say_int(temp, ctx.rng)} độ"))
        ctx.call("aquarium.get_status")
        ctx.ask("aquarium.set_temperature", "tank_id")
    else:
        ctx.say(ctx.pick("đổi giờ cho cá ăn thành 7 giờ sáng với 5 giờ chiều", "cài giờ cho cá ăn tám giờ sáng"))
        ctx.call("aquarium.get_status")
        ctx.ask("aquarium.set_feeding_times", "tank_id")


@template("aquarium", 0.5)
def aq_keep_temp(ctx: Ctx):
    """"Bật đèn với chỉnh nước 28 độ, à thôi nhiệt độ để nguyên": only the light."""
    st, said = aq_state(ctx, 1)
    t = st["tanks"][0]
    t["light"] = "off"
    ctx.install("aquarium", st)
    tank = said[0]
    temp = ctx.rng.choice([27, 28, 29])
    ctx.say_as({
        "north": [f"Bật đèn {tank} với chỉnh nước lên {temp} độ, à thôi, nhiệt độ cứ để nguyên, bật đèn thôi.",
                  f"Ừm bật đèn {tank}, rồi tăng nhiệt độ lên {temp}... à mà thôi, nhiệt độ giữ như cũ."],
        "central": [f"Bật đèn {tank} với chỉnh nước lên {temp} độ, à thôi, nhiệt độ để nguyên, bật đèn thôi nghe.",
                    f"Bật đèn {tank}, rồi tăng nhiệt độ lên {temp}... à mà thôi, nhiệt độ cứ để rứa."],
        "south": [f"Bật đèn {tank} với chỉnh nước lên {temp} độ, à thôi, nhiệt độ cứ để y vậy, bật đèn thôi nha.",
                  f"Ờ bật đèn {tank}, rồi tăng nhiệt lên {temp}... à mà thôi, nhiệt độ để vậy đi."]}, "keep")
    ctx.call("aquarium.get_status")
    ctx.call("aquarium.set_light", tank_id=t["id"], power="on")


@template("aquarium", 0.5)
def aq_feed_then_light(ctx: Ctx):
    """An afterthought: "cho cá ăn nhé. À tiện tắt đèn bể luôn"."""
    st, said = aq_state(ctx, 1)
    t = st["tanks"][0]
    t["light"] = "on"
    ctx.install("aquarium", st)
    tank = said[0]
    ctx.say_as({
        "north": [f"Cho {tank} ăn một phần nhé. À tiện thì tắt đèn bể luôn.", f"Bấm cho cá ăn ở {tank} đi em... à, tắt cả đèn bể nữa nhé."],
        "central": [f"Cho {tank} ăn một phần nghe. À tiện tắt đèn bể luôn.", f"Cho cá ở {tank} ăn đi con... à, tắt luôn cái đèn bể nghe."],
        "south": [f"Cho {tank} ăn một phần nha. À tiện tắt đèn bể luôn.", f"Cho cá ở {tank} ăn đi em... à, tắt luôn đèn bể nghen."]},
        "afterthought")
    ctx.call("aquarium.get_status")
    ctx.call("aquarium.feed_now", tank_id=t["id"], portions=1 if "một phần" in ctx.text else None)
    ctx.call("aquarium.set_light", tank_id=t["id"], power="off")


@template("aquarium", 0.3, "none")
def aq_status(ctx: Ctx):
    st, said = aq_state(ctx, 1)
    ctx.install("aquarium", st)
    ctx.say_as({"north": [f"Nước {said[0]} đang bao nhiêu độ thế?", "Máy cho cá ăn còn mấy phần thức ăn nhỉ?"],
                "central": [f"Nước {said[0]} đang bao nhiêu độ rứa?", "Máy cho cá ăn còn mấy phần đồ ăn rứa con?"],
                "south": [f"Nước {said[0]} đang nhiêu độ vậy em?", "Máy cho cá ăn còn mấy phần thức ăn vậy?",
                          "Đèn bể cá đang bật hay tắt vậy em?"]})
    ctx.call("aquarium.get_status")


# =============================================================================================================
# birthday_cake
# =============================================================================================================
BAKERIES = [("Tiệm bánh Mây", "tiệm Mây"), ("Hạnh Phúc Bakery", "tiệm Hạnh Phúc"), ("Tiệm bánh Nhà Gạo", "tiệm Nhà Gạo"),
            ("Bếp bánh Cô Ba", "tiệm Cô Ba"), ("Mộc Bakery", "tiệm Mộc")]
# (name, flavor, how it is said: a part of the name, so search_cakes finds it)
CAKES = [("Bánh kem dâu tây", "dâu tây", "bánh kem dâu"), ("Bánh kem socola", "socola", "bánh kem socola"),
         ("Bánh mousse chanh dây", "chanh dây", "bánh mousse chanh dây"), ("Bánh bông lan trứng muối", "trứng muối", "bánh bông lan trứng muối"),
         ("Bánh kem trà xanh", "trà xanh", "bánh kem trà xanh"), ("Bánh tiramisu", "cà phê", "bánh tiramisu"),
         ("Bánh kem bắp", "bắp", "bánh kem bắp"), ("Bánh kem sầu riêng", "sầu riêng", "bánh kem sầu riêng"),
         ("Bánh kem phô mai việt quất", "việt quất", "bánh kem phô mai việt quất")]
MESSAGES = ["Mừng sinh nhật mẹ", "Chúc mừng sinh nhật bố", "Happy Birthday {n}", "Mừng thọ bà", "Sinh nhật vui vẻ {n}",
            "Chúc mừng sinh nhật {n}", "Happy Anniversary", "Mừng tân gia"]
KID_NAMES = ["Bi", "Na", "Su", "Linh", "Tôm", "Bống", "Khang", "Mai Anh"]


def cake_state(ctx: Ctx, orders=0):
    bakeries = ctx.rng.sample(BAKERIES, 3)
    rows = []
    for b, _ in bakeries:
        for name, flavor, _ in ctx.rng.sample(CAKES, 4):
            for size in ctx.rng.sample([16, 18, 20, 24], ctx.rng.choice([1, 2])):
                rows.append({"name": name, "bakery": b, "flavor": flavor, "size_cm": size,
                             "price": {16: 280000, 18: 350000, 20: 420000, 24: 560000}[size] + ctx.rng.choice([0, 20000, 50000])})
    ctx.rng.shuffle(rows)
    for i, r in zip(make_ids(ctx, ["cake", "bk", "banh"], len(rows)), rows):
        r["id"] = i
    st = {"cakes": rows, "orders": []}
    for k in range(orders):
        c = ctx.rng.choice(rows)
        t = _later(ctx, days=(1, 2, 3), hours=(9, 10, 16, 17, 18))
        st["orders"].append({"id": f"ck_{k + 1:02d}", "cake_id": c["id"], "cake": c["name"], "message": _cake_msg(ctx), "time": iso(t),
                             "delivery": "pickup", "total": c["price"], "status": "confirmed"})
    return st, bakeries


def _cake_msg(ctx: Ctx) -> str:
    return ctx.rng.choice(MESSAGES).format(n=ctx.rng.choice(KID_NAMES))


def _cake_hits(st, said, size=None):
    q = fold(said)
    return [c for c in st["cakes"] if (size is None or c["size_cm"] == size) and q in fold(c["name"] + " " + c["flavor"] + " " + c["bakery"])]


def _home(ctx: Ctx) -> str:
    home = str(ctx.profile.get("home_address") or "").strip()
    if not home:
        raise Skip("no home address")
    return home


def _unique_cake(ctx: Ctx, st):
    """(cake, said, size or None): a cake that search_cakes finds alone, by its kind or by its kind and size."""
    opts = []
    for _, _, said in CAKES:
        if len(_cake_hits(st, said)) == 1:
            opts.append((_cake_hits(st, said)[0], said, None))
        for size in (16, 18, 20, 24):
            hits = _cake_hits(st, said, size)
            if len(hits) == 1 and len(_cake_hits(st, said)) > 1:
                opts.append((hits[0], said, size))
    if not opts:
        raise Skip("no cake found alone")
    return ctx.rng.choice(opts)


@template("birthday_cake", 1.4)
def cake_order(ctx: Ctx):
    """Search by the cake said (and its size), then order: pickup, or delivery to the home address of the profile."""
    st, _ = cake_state(ctx)
    cake, said, size = _unique_cake(ctx, st)
    ctx.install("birthday_cake", st)
    t = _later(ctx, days=(1, 1, 2, 3), hours=(9, 10, 16, 17, 18, 19), minutes=(0, 30))
    msg = _cake_msg(ctx) if ctx.chance(0.7) else None
    deliver = ctx.chance(0.4)
    address = _home(ctx) if deliver else None
    sz = f" cỡ {size}" if size else ""
    write = f", ghi chữ {msg}" if msg else ""
    how = ctx.pick(f"giao về nhà lúc {_when(ctx, t)}", f"{_when(ctx, t)} giao tới nhà") if deliver else \
        ctx.pick(f"{_when(ctx, t)} {ctx.voice.me()} qua lấy", f"tự đến lấy lúc {_when(ctx, t)}")
    ctx.say(ctx.pick(f"đặt một cái {said}{sz}{write}, {how}", f"đặt {said}{sz} {how}{write}"))
    ctx.call("birthday_cake.search_cakes", query=said, size_cm=size)
    ctx.call("birthday_cake.place_order", cake_id=cake["id"], time=iso(t), delivery="delivery" if deliver else "pickup",
             message=msg, address=address)


@template("birthday_cake", 0.6, "ask")
def cake_order_ask(ctx: Ctx):
    """A cake found alone but no time said -> ask for the time; a kind with several cakes -> ask which cake."""
    st, _ = cake_state(ctx)
    if ctx.chance(0.5):
        _cake, said, size = _unique_cake(ctx, st)
        ctx.install("birthday_cake", st)
        sz = f" cỡ {size}" if size else ""
        ctx.say(ctx.pick(f"đặt {said}{sz} ghi chữ {_cake_msg(ctx)}, {ctx.voice.me()} tự qua lấy", f"đặt giúp một cái {said}{sz}, qua tiệm lấy"))
        ctx.call("birthday_cake.search_cakes", query=said, size_cm=size)
        ctx.ask("birthday_cake.place_order", "time")
        return
    opts = [said for _, _, said in CAKES if len({(c["bakery"], c["size_cm"]) for c in _cake_hits(st, said)}) >= 2]
    if not opts:
        raise Skip("no kind with several cakes")
    said = ctx.rng.choice(opts)
    ctx.install("birthday_cake", st)
    t = _later(ctx, days=(1, 2), hours=(10, 17, 18))
    ctx.say(ctx.pick(f"đặt {said} cho {ctx.rng.choice(KID_NAMES)}, {_when(ctx, t)} giao về nhà", f"đặt một cái {said}, {_when(ctx, t)} qua lấy"))
    ctx.call("birthday_cake.search_cakes", query=said)
    ctx.ask("birthday_cake.place_order", "cake_id")


@template("birthday_cake", 0.8)
def cake_change_time(ctx: Ctx):
    st, _ = cake_state(ctx, orders=ctx.rng.choice([1, 1, 2]))
    o = ctx.rng.choice(st["orders"])
    if len({x["cake"] for x in st["orders"]}) < len(st["orders"]):
        raise Skip("two orders of the same cake")
    old = datetime.fromisoformat(o["time"])
    ctx.install("birthday_cake", st)
    new = at(ctx, old, ctx.rng.choice([h for h in (9, 10, 15, 16, 17, 18, 19) if h != old.hour]), ctx.rng.choice([0, 30]))
    if len(st["orders"]) == 2:
        which = ctx.pick(f"cái bánh {o['cake'].lower().replace('bánh ', '', 1)}", f"đơn {o['cake'].lower()}")
    else:
        which = ctx.pick("bánh kem", "cái bánh")
    ctx.say(ctx.pick(f"dời giờ lấy {which} sang {_hm(ctx, new)}", f"đổi giờ nhận {which} thành {_hm(ctx, new)}",
                     f"{which} cho {ctx.voice.me()} lấy lúc {_hm(ctx, new)} thay vì giờ cũ"))
    ctx.call("birthday_cake.my_orders")
    ctx.call("birthday_cake.change_time", order_id=o["id"], time=iso(new))


@template("birthday_cake", 0.6)
def cake_cancel(ctx: Ctx):
    st, _ = cake_state(ctx, orders=1)
    o = st["orders"][0]
    ctx.install("birthday_cake", st)
    ctx.say(ctx.pick("huỷ đơn bánh kem đã đặt", f"thôi không lấy {o['cake'].lower()} nữa, huỷ đơn đi", "huỷ cái bánh sinh nhật đặt hôm qua"))
    ctx.call("birthday_cake.my_orders")
    ctx.call("birthday_cake.cancel_order", order_id=o["id"])


@template("birthday_cake", 0.9)
def cake_from_history(ctx: Ctx):
    """History: a search listed the cakes of two bakeries; "lấy cái của tiệm Mây đó" orders without searching again."""
    st, bakeries = cake_state(ctx)
    opts = [(said, hits) for _, _, said in CAKES for hits in [_cake_hits(st, said)]
            if len(hits) == 2 and hits[0]["bakery"] != hits[1]["bakery"]]
    if not opts:
        raise Skip("no kind at two bakeries")
    said, hits = ctx.rng.choice(opts)
    ctx.install("birthday_cake", st)
    listed = "; ".join(f"{c['name']} {c['size_cm']} cm của {c['bakery']}, {c['price'] // 1000} nghìn" for c in hits)
    ctx.past(ctx.pick(f"Tìm giúp anh {said} xem tiệm nào có.", f"Có tiệm nào bán {said} không em?"),
             f"Có hai bánh: {listed}.", ("birthday_cake.search_cakes", {"query": said}))
    c = ctx.rng.choice(hits)
    spoken = next(s for b, s in bakeries if b == c["bakery"])
    n = ctx.rng.choice(KID_NAMES)
    t = _later(ctx, days=(1, 2), hours=(15, 16, 17), minutes=(0, 30))
    w = _when(ctx, t)
    msg = f"Happy Birthday {n}"
    ctx.say_as({
        "north": [f"Lấy cái của {spoken} đấy, ghi chữ {msg}, {w} anh qua lấy nhé.", f"Ừ đặt cái bên {spoken}, ghi {msg}, {w} chị tự đến lấy."],
        "central": [f"Lấy cái của {spoken} đó, ghi chữ {msg}, {w} anh qua lấy nghe.", f"Ừ đặt cái bên {spoken}, ghi {msg}, {w} cô qua lấy nghe."],
        "south": [f"Lấy cái của {spoken} đó, ghi chữ {msg}, {w} anh ghé lấy nha.", f"Ừ đặt cái bên {spoken}, ghi {msg}, {w} chị tự qua lấy nghen."]},
        "english")
    ctx.call("birthday_cake.place_order", cake_id=c["id"], time=iso(t), delivery="pickup", message=msg)


@template("birthday_cake", 0.7)
def cake_from_family_chat(ctx: Ctx):
    """"Nhóm gia đình chốt bánh gì thì đặt cái đó": read the group chat, then search the cake it names and order it."""
    st, _ = cake_state(ctx)
    cake, said, size = _unique_cake(ctx, st)
    chats = own(ctx, "chat_ott").get("chats") or []
    groups = [c for c in chats if c.get("type") == "group" and sum(fold(c["name"]) in fold(x.get("name") or "") for x in chats) == 1]
    groups = [c for c in groups if any(w in fold(c["name"]) for w in ("gia dinh", "nha ", "ho hang", "anh em"))] or groups
    if not groups:
        raise Skip("no group chat")
    g = ctx.rng.choice(groups)
    a, b = (g.get("members") or ["Mẹ", "Lan"])[:2] if len(g.get("members") or []) >= 2 else ("Mẹ", "Lan")
    day = ctx.now + timedelta(days=ctx.rng.choice([2, 3, 4]))
    t = at(ctx, day, ctx.rng.choice([17, 18, 19]), 0)
    sz = f" cỡ {size}" if size else ""
    g["messages"] = list(g.get("messages") or []) + [
        {"from": a, "content": f"Sinh nhật bà {_say_day(ctx, day)} mình đặt {said}{sz} nhé", "time": iso(ctx.now - timedelta(hours=3))},
        {"from": b, "content": "Dạ được, bà thích vị đó lắm", "time": iso(ctx.now - timedelta(hours=2))}]
    ctx.install("birthday_cake", st)
    home = _home(ctx)
    msg = ctx.pick("Mừng thọ bà", "Chúc bà sống lâu trăm tuổi")
    w = _when(ctx, t)
    gname = spoken_name(g["name"])
    ctx.say_as({
        "north": [f"Nhóm {gname} chốt bánh gì ấy nhỉ, đặt cái đó giao về nhà {w}, ghi chữ {msg} nhé.",
                  f"Đọc nhóm {gname} xem mọi người chọn bánh nào, rồi đặt bánh đó giao tới nhà lúc {w}, ghi {msg}."],
        "central": [f"Nhóm {gname} chốt bánh chi rồi đó, đặt cái đó giao về nhà {w}, ghi chữ {msg} nghe.",
                    f"Coi nhóm {gname} chọn bánh nào, rồi đặt bánh đó giao tới nhà {w}, ghi {msg} nghe con."],
        "south": [f"Nhóm {gname} chốt bánh gì rồi á, đặt cái đó giao về nhà {w}, ghi chữ {msg} nha.",
                  f"Coi nhóm {gname} chọn bánh nào, rồi đặt bánh đó giao tới nhà {w}, ghi {msg} nghen."]})
    ctx.call("chat_ott.list_chats")
    ctx.call("chat_ott.read_chat", chat_id=g["id"])
    ctx.call("birthday_cake.search_cakes", query=said, size_cm=size)
    ctx.call("birthday_cake.place_order", cake_id=cake["id"], time=iso(t), delivery="delivery", message=msg, address=home)


@template("birthday_cake", 0.5)
def cake_keep_time(ctx: Ctx):
    """"Dời giờ lấy bánh... à thôi giữ giờ cũ, nhắn Hà là 6 giờ mang bánh qua": only the message."""
    st, _ = cake_state(ctx, orders=1)
    o = st["orders"][0]
    old = datetime.fromisoformat(o["time"])
    person, who = _tell(ctx)
    ctx.install("birthday_cake", st)
    new = old.hour + ctx.rng.choice([1, 2])
    msg = f"{_hm(ctx, old)} mang bánh qua"
    ctx.say_as({
        "north": [f"Dời giờ lấy bánh sang {say_time(new, 0, ctx.rng)}, à thôi, cứ giữ giờ cũ, nhắn {who} là {msg} nhé.",
                  f"Đổi giờ nhận bánh... à mà thôi, để nguyên giờ đấy, nhắn tin cho {who} là {msg}."],
        "central": [f"Dời giờ lấy bánh sang {say_time(new, 0, ctx.rng)}, à thôi, cứ giữ giờ cũ, nhắn {who} là {msg} nghe.",
                    f"Đổi giờ nhận bánh... à mà thôi, để rứa, nhắn {who} là {msg} nghe."],
        "south": [f"Dời giờ lấy bánh qua {say_time(new, 0, ctx.rng)}, à thôi, cứ để giờ cũ, nhắn {who} là {msg} nha.",
                  f"Đổi giờ nhận bánh... à mà thôi, để y vậy, nhắn {who} là {msg} nghen."]}, "keep")
    ctx.call("contacts.search", query=who)
    ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("birthday_cake", 0.3, "none")
def cake_orders_question(ctx: Ctx):
    st, _ = cake_state(ctx, orders=1)
    ctx.install("birthday_cake", st)
    ctx.say_as({"north": ["Bánh kem đặt rồi mấy giờ thì lấy được nhỉ?", "Đơn bánh sinh nhật của mình thế nào rồi em?"],
                "central": ["Bánh kem đặt rồi mấy giờ lấy được rứa?", "Đơn bánh sinh nhật của tui răng rồi con?"],
                "south": ["Bánh kem đặt rồi mấy giờ lấy được vậy em?", "Bánh kem đặt hết bao nhiêu tiền vậy ta?"]})
    ctx.call("birthday_cake.my_orders")


# =============================================================================================================
# savings_goals
# =============================================================================================================
GOALS = [("Du lịch Phú Quốc", "hũ du lịch Phú Quốc", 15_000_000), ("Mua xe máy", "hũ mua xe", 40_000_000),
         ("Quỹ khẩn cấp", "quỹ khẩn cấp", 30_000_000), ("Học tiếng Anh", "hũ học tiếng Anh", 12_000_000),
         ("Mua laptop", "hũ mua laptop", 25_000_000), ("Tết", "hũ Tết", 10_000_000), ("Sửa nhà", "hũ sửa nhà", 80_000_000),
         ("Quà sinh nhật mẹ", "hũ quà sinh nhật mẹ", 5_000_000), ("Đám cưới", "hũ đám cưới", 100_000_000)]
NEW_GOALS = [("Mua iPhone", "mua iPhone", 30_000_000), ("Đi Đà Lạt", "đi Đà Lạt", 8_000_000), ("Mua máy ảnh", "mua máy ảnh", 20_000_000),
             ("Học lái xe", "học lái xe", 18_000_000), ("Mua tủ lạnh", "mua tủ lạnh", 15_000_000), ("Học phí", "đóng học phí", 25_000_000)]


def sg_state(ctx: Ctx, n=None, wallet=None):
    goals = ctx.rng.sample(GOALS, n or ctx.rng.randint(2, 4))
    ids = make_ids(ctx, ["goal", "hu", "jar"], len(goals))
    rows = []
    for i, (name, _, target) in zip(ids, goals):
        saved = ctx.rng.randrange(0, target, 500_000)
        rows.append({"id": i, "name": name, "target": target, "saved": saved,
                     "deadline": _ymd(ctx.now + timedelta(days=ctx.rng.choice([60, 120, 200, 365]))),
                     "auto": ctx.rng.choice([None, None, {"amount": 500_000, "day": 10}])})
    st = {"wallet_balance": wallet if wallet is not None else ctx.rng.choice([800_000, 2_500_000, 6_000_000, 12_000_000]), "goals": rows}
    return st, goals


@template("savings_goals", 1.2)
def sg_deposit(ctx: Ctx):
    st, goals = sg_state(ctx, wallet=ctx.rng.choice([3_000_000, 6_000_000, 12_000_000]))
    k = ctx.rng.randrange(len(goals))
    g = st["goals"][k]
    ctx.install("savings_goals", st)
    amount = ctx.rng.choice([200_000, 500_000, 1_000_000, 1_500_000, 2_000_000])
    m = say_money(amount, ctx.rng)
    ctx.say(ctx.pick(f"bỏ {m} vào {goals[k][1]}", f"nạp {m} vào {goals[k][1]}", f"cho {m} vào {goals[k][1]} đi"))
    ctx.call("savings_goals.list_goals")
    ctx.call("savings_goals.deposit", goal_id=g["id"], amount=amount)


@template("savings_goals", 0.8)
def sg_create(ctx: Ctx):
    """Create a jar: nothing to read, the values are all said."""
    st, _ = sg_state(ctx)
    ctx.install("savings_goals", st)
    name, said, target = ctx.rng.choice(NEW_GOALS)
    t = say_money(target, ctx.rng)
    if ctx.chance(0.5):
        d = (ctx.now + timedelta(days=ctx.rng.choice([60, 90, 150, 240]))).replace(day=1)
        ctx.say(ctx.pick(f"tạo hũ tiết kiệm {said}, mục tiêu {t}, hạn ngày 1 tháng {d.month}" + (" năm sau" if d.year > ctx.now.year else ""),
                         f"mở một hũ mới để {said}, cần {t}, trước ngày 1 tháng {d.month}" + (" năm sau" if d.year > ctx.now.year else "")))
        ctx.call("savings_goals.create_goal", name=name, target=target, deadline=_ymd(d))
    else:
        ctx.say(ctx.pick(f"tạo hũ tiết kiệm {said}, mục tiêu {t}", f"lập một hũ {said} {t}"))
        ctx.call("savings_goals.create_goal", name=name, target=target)


@template("savings_goals", 0.8)
def sg_auto(ctx: Ctx):
    st, goals = sg_state(ctx)
    k = ctx.rng.randrange(len(goals))
    g = st["goals"][k]
    ctx.install("savings_goals", st)
    amount = ctx.rng.choice([300_000, 500_000, 1_000_000, 2_000_000])
    day = ctx.rng.choice([1, 5, 10, 15, 25])
    ctx.say(ctx.pick(f"mỗi tháng tự động bỏ {say_money(amount, ctx.rng)} vào {goals[k][1]} vào ngày {say_int(day, ctx.rng)}",
                     f"cài tự nạp {goals[k][1]} {say_money(amount, ctx.rng)} mỗi tháng, ngày {day}",
                     f"ngày {say_int(day, ctx.rng)} hàng tháng chuyển {say_money(amount, ctx.rng)} vào {goals[k][1]}"))
    ctx.call("savings_goals.list_goals")
    ctx.call("savings_goals.set_auto_save", goal_id=g["id"], amount=amount, day=day)


@template("savings_goals", 0.8)
def sg_condition(ctx: Ctx):
    """A condition on what the read returns: the wallet balance, or what the jar still lacks (the amount is computed)."""
    st, goals = sg_state(ctx)
    k = ctx.rng.randrange(len(goals))
    g = st["goals"][k]
    jar = goals[k][1]
    if ctx.chance(0.5):
        limit = ctx.rng.choice([2_000_000, 3_000_000, 5_000_000])
        amount = ctx.rng.choice([500_000, 1_000_000])
        ctx.install("savings_goals", st)
        lm, am = say_money(limit, ctx.rng), say_money(amount, ctx.rng)
        ctx.say_as({
            "north": [f"Ví còn trên {lm} thì bỏ {am} vào {jar} nhé, không thì thôi.", f"Nếu số dư ví hơn {lm} thì nạp {am} vào {jar}."],
            "central": [f"Ví còn trên {lm} thì bỏ {am} vô {jar} nghe, không thì thôi.", f"Coi ví còn hơn {lm} thì nạp {am} vô {jar} nghe con."],
            "south": [f"Ví còn trên {lm} thì bỏ {am} vô {jar} nha, hông thì thôi.", f"Coi ví còn hơn {lm} hông, có thì nạp {am} vô {jar} nghen."]})
        ctx.call("savings_goals.list_goals")
        if st["wallet_balance"] > limit:
            ctx.call("savings_goals.deposit", goal_id=g["id"], amount=amount)
        return
    lack = g["target"] - g["saved"]
    st["wallet_balance"] = ctx.rng.choice([lack + 1_000_000, lack + 5_000_000, max(lack // 2, 100_000)])
    ctx.install("savings_goals", st)
    ctx.say_as({
        "north": [f"{jar.capitalize()} còn thiếu bao nhiêu thì bỏ cho đủ luôn, ví không đủ thì thôi nhé.",
                  f"Nạp nốt số còn thiếu vào {jar} cho đủ mục tiêu, nếu ví đủ tiền."],
        "central": [f"{jar.capitalize()} còn thiếu bao nhiêu thì bỏ cho đủ luôn, ví không đủ thì thôi nghe."],
        "south": [f"{jar.capitalize()} còn thiếu nhiêu thì bỏ cho đủ luôn, ví hông đủ thì thôi nha.",
                  f"Nạp nốt phần còn thiếu vô {jar} cho đủ, ví đủ tiền thì làm luôn nghen."]})
    ctx.call("savings_goals.list_goals")
    if st["wallet_balance"] >= lack:
        ctx.call("savings_goals.deposit", goal_id=g["id"], amount=lack)


@template("savings_goals", 0.7)
def sg_withdraw_send(ctx: Ctx):
    """Two apps: take money out of a jar, then send it with the e-wallet to a contact."""
    st, goals = sg_state(ctx)
    k = ctx.rng.randrange(len(goals))
    g = st["goals"][k]
    amount = ctx.rng.choice([500_000, 1_000_000, 2_000_000, 3_000_000])
    g["saved"] = max(g["saved"], amount + 1_000_000)
    wallet = own(ctx, "ewallet")
    wallet["balance"] = max(int(wallet.get("balance") or 0), amount + ctx.rng.choice([200_000, 1_500_000]))
    person, name = contact(ctx)
    who = spoken_name(name)
    ctx.install("savings_goals", st)
    m = say_money(amount, ctx.rng)
    jar = goals[k][1]
    ctx.say_as({
        "north": [f"Rút {m} từ {jar} ra, rồi chuyển cho {who} qua ví nhé.", f"Lấy {m} trong {jar} về ví, xong chuyển khoản cho {who} số đó."],
        "central": [f"Rút {m} từ {jar} ra, rồi chuyển cho {who} qua ví nghe.", f"Lấy {m} trong {jar} về ví, xong chuyển cho {who} nghe con."],
        "south": [f"Rút {m} từ {jar} ra, rồi chuyển cho {who} qua ví nha.", f"Lấy {m} trong {jar} về ví, xong chuyển cho {who} luôn nghen."]})
    ctx.call("savings_goals.list_goals")
    ctx.call("savings_goals.withdraw", goal_id=g["id"], amount=amount)
    ctx.call("contacts.search", query=name)
    ctx.call("ewallet.transfer", contact_id=person["id"], amount=amount)


@template("savings_goals", 0.5, "ask")
def sg_ask(ctx: Ctx):
    """"Bỏ 300 nghìn vào hũ" with several jars -> read, ask which; "tạo hũ mua xe" with no target -> ask, nothing to read."""
    st, _goals = sg_state(ctx)
    ctx.install("savings_goals", st)
    if ctx.chance(0.6):
        m = say_money(ctx.rng.choice([300_000, 500_000, 1_000_000]), ctx.rng)
        ctx.say(ctx.pick(f"bỏ {m} vào hũ tiết kiệm", f"nạp {m} vào hũ"))
        ctx.call("savings_goals.list_goals")
        ctx.ask("savings_goals.deposit", "goal_id")
        return
    name, said, _ = ctx.rng.choice(NEW_GOALS)
    ctx.say(ctx.pick(f"tạo cho {ctx.voice.me()} một hũ tiết kiệm {said}", f"mở hũ mới tên {name}"))
    ctx.ask("savings_goals.create_goal", "target")


@template("savings_goals", 0.6)
def sg_amount_repair(ctx: Ctx):
    st, goals = sg_state(ctx, wallet=10_000_000)
    k = ctx.rng.randrange(len(goals))
    g = st["goals"][k]
    ctx.install("savings_goals", st)
    a, b = ctx.rng.sample([500_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000], 2)
    sa, sb, jar = say_money(a, ctx.rng), say_money(b, ctx.rng), goals[k][1]
    ctx.say_as({
        "north": [f"Nạp vào {jar} {sa}, à nhầm, {sb} thôi.", f"Bỏ {sa}... à không, {sb} vào {jar} nhé."],
        "central": [f"Nạp vô {jar} {sa}, à lộn, {sb} thôi nghe.", f"Bỏ {sa}... à không, {sb} vô {jar} nghe."],
        "south": [f"Nạp vô {jar} {sa}, à lộn, {sb} thôi nha.", f"Bỏ {sa}... à hông, {sb} vô {jar} nghen."]}, "repair")
    ctx.call("savings_goals.list_goals")
    ctx.call("savings_goals.deposit", goal_id=g["id"], amount=b)


@template("savings_goals", 0.6)
def sg_from_history(ctx: Ctx):
    """History: the jars were listed in an earlier turn; "bỏ thêm vào hũ đó" uses its ID without reading again."""
    st, goals = sg_state(ctx, wallet=8_000_000)
    k = ctx.rng.randrange(len(goals))
    g = st["goals"][k]
    ctx.install("savings_goals", st)
    listed = "; ".join(f"{x['name']} {x['saved'] // 1_000_000} triệu trên {x['target'] // 1_000_000} triệu" for x in st["goals"])
    ctx.past(ctx.pick("Các hũ tiết kiệm của anh được bao nhiêu rồi?", "Xem giúp chị mấy hũ tiết kiệm đang có bao nhiêu."),
             f"Ví còn {st['wallet_balance'] // 1_000_000} triệu. Các hũ: {listed}.", ("savings_goals.list_goals", {}))
    amount = ctx.rng.choice([500_000, 1_000_000, 2_000_000])
    m = say_money(amount, ctx.rng)
    short = g["name"]
    ctx.say_as({
        "north": [f"Ừ bỏ thêm {m} vào hũ {short} đấy.", f"Thế nạp {m} vào hũ {short} nhé."],
        "central": [f"Rứa bỏ thêm {m} vô hũ {short} đó nghe.", f"Ừ nạp {m} vô hũ {short} nghe."],
        "south": [f"Ừ bỏ thêm {m} vô hũ {short} đó nha.", f"Vậy nạp {m} vô hũ {short} nghen."]})
    ctx.call("savings_goals.deposit", goal_id=g["id"], amount=amount)


@template("savings_goals", 0.3, "none")
def sg_question(ctx: Ctx):
    st, goals = sg_state(ctx)
    ctx.install("savings_goals", st)
    jar = ctx.rng.choice(goals)[1]
    ctx.say_as({"north": [f"{jar.capitalize()} được bao nhiêu rồi nhỉ?", "Các hũ tiết kiệm của mình có tổng cộng bao nhiêu thế?"],
                "central": [f"{jar.capitalize()} được bao nhiêu rồi rứa?"],
                "south": [f"{jar.capitalize()} được nhiêu rồi vậy em?", "Mấy hũ tiết kiệm của mình có bao nhiêu tiền vậy ta?"]})
    ctx.call("savings_goals.list_goals")


# =============================================================================================================
# apartment
# =============================================================================================================
FEE_KINDS = [("phí quản lý", ["phí quản lý", "tiền quản lý"], (450_000, 980_000)), ("tiền nước", ["tiền nước"], (120_000, 420_000)),
             ("phí gửi xe máy", ["phí gửi xe máy", "tiền gửi xe máy"], (120_000, 240_000)),
             ("phí gửi ô tô", ["phí gửi ô tô", "tiền gửi xe hơi"], (1_200_000, 1_800_000))]
AMENITIES = [("Khu BBQ tầng thượng", "khu BBQ", "16:00", "22:00"), ("Sân tennis", "sân tennis", "06:00", "21:00"),
             ("Phòng sinh hoạt cộng đồng", "phòng sinh hoạt chung", "08:00", "21:00"), ("Phòng gym", "phòng gym", "05:00", "22:00"),
             ("Sân cầu lông", "sân cầu lông", "06:00", "21:00")]
GUESTS = ["Nguyễn Văn Hùng", "Trần Thị Mai", "Lê Minh Khoa", "Phạm Thu Hà", "Đỗ Quang Huy", "Võ Thanh Tâm", "Bùi Ngọc Anh"]
PLATES = ["51G-123.45", "30A-678.90", "43A-246.81", "29H-135.79", "59X2-468.12"]
ISSUES = [("elevator", ["thang máy số {n} bị kẹt", "thang máy số {n} kêu to lắm"]),
          ("electricity", ["đèn hành lang tầng {f} bị cháy", "ổ điện ngoài hành lang tầng {f} bị chập"]),
          ("water", ["nhà {ctx_me} bị rò nước ở trần nhà tắm", "nước sinh hoạt bị đục"]),
          ("cleaning", ["rác ở tầng {f} chưa ai dọn", "sảnh tầng {f} bẩn quá"]),
          ("security", ["cửa thoát hiểm tầng {f} bị hỏng khoá", "có người lạ đi lại ở tầng hầm"])]


def apt_state(ctx: Ctx, unpaid=None, need_fee=None, need_amenity=None):
    """Fees of this month (the first `unpaid` of them unpaid) and of last month (paid), and 2-4 shared amenities.
    `need_fee` / `need_amenity`: a fee kind / amenity (spoken name) that must be there, first."""
    month = ctx.now.month
    fees = []
    kinds = ctx.rng.sample(FEE_KINDS, ctx.rng.randint(2, 4))
    if need_fee:
        kinds = [k for k in FEE_KINDS if k[0] == need_fee] + [k for k in kinds if k[0] != need_fee]
    n_unpaid = unpaid if unpaid is not None else ctx.rng.randint(0, len(kinds))
    for j, (kind, _, (lo, hi)) in enumerate(kinds):
        fees.append({"month": f"{ctx.now.year}-{month:02d}", "kind": kind, "amount": ctx.rng.randrange(lo, hi, 10_000),
                     "due": _ymd(ctx.now + timedelta(days=ctx.rng.choice([5, 10, 15]))), "status": "unpaid" if j < n_unpaid else "paid"})
    prev = (ctx.now.replace(day=1) - timedelta(days=1))
    for kind, _, (lo, hi) in kinds[:2]:
        fees.append({"month": f"{prev.year}-{prev.month:02d}", "kind": kind, "amount": ctx.rng.randrange(lo, hi, 10_000),
                     "due": _ymd(prev.replace(day=15)), "status": "paid"})
    for i, f in zip(make_ids(ctx, ["fee", "pf", "hd"], len(fees)), fees):
        f["id"] = i
    ams = ctx.rng.sample(AMENITIES, ctx.rng.randint(2, 4))
    if need_amenity:
        ams = [a for a in AMENITIES if a[1] == need_amenity] + [a for a in ams if a[1] != need_amenity]
    amenities = [{"id": i, "name": a[0], "open": a[2], "close": a[3]} for i, a in zip(make_ids(ctx, ["am", "ti"], len(ams)), ams)]
    return {"fees": fees, "guests": [], "amenities": amenities, "bookings": [], "tickets": []}, kinds, ams


@template("apartment", 1.0)
def apt_pay(ctx: Ctx):
    """"Đóng hết phí còn nợ": list the unpaid fees, one pay_fee each; "đóng tiền nước" pays that one."""
    st, kinds, _ = apt_state(ctx, unpaid=ctx.rng.choice([1, 2, 3]))
    unpaid = [f for f in st["fees"] if f["status"] == "unpaid"]
    ctx.install("apartment", st)
    if ctx.chance(0.5):
        ctx.say(ctx.pick("đóng hết các khoản phí chung cư còn nợ", "trả hết mấy khoản phí chung cư chưa đóng",
                         "phí chung cư khoản nào chưa đóng thì đóng hết"))
        ctx.call("apartment.list_fees", status="unpaid")
        for f in unpaid:
            ctx.call("apartment.pay_fee", fee_id=f["id"])
        return
    f = ctx.rng.choice(unpaid)
    said = ctx.rng.choice(next(k[1] for k in kinds if k[0] == f["kind"]))
    ctx.say(ctx.pick(f"đóng {said} chung cư tháng này", f"trả {said} tháng {ctx.now.month} cho chung cư", f"đóng giúp {said} tháng này"))
    ctx.call("apartment.list_fees")
    ctx.call("apartment.pay_fee", fee_id=f["id"])


@template("apartment", 1.0)
def apt_guest(ctx: Ctx):
    """Register a guest: every value is said, nothing to read."""
    st, _, _ = apt_state(ctx)
    ctx.install("apartment", st)
    name = ctx.rng.choice(GUESTS)
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1, 2, 3]))
    dword = _say_day(ctx, day)
    plate = ctx.rng.choice(PLATES) if ctx.chance(0.5) else None
    car = f", đi xe biển số {plate}" if plate else ""
    ctx.say(ctx.pick(f"{dword} có khách tên {name} tới chơi{car}, đăng ký với bảo vệ",
                     f"đăng ký khách {name} đến nhà {dword}{car}", f"báo bảo vệ {dword} có khách tên {name} ghé{car}"))
    ctx.call("apartment.register_guest", name=name, date=_ymd(day), plate=plate)


@template("apartment", 1.0)
def apt_amenity(ctx: Ctx):
    """Book a shared amenity; "nếu còn trống thì đặt" stops after the read when the slot is taken."""
    st, _, ams = apt_state(ctx)
    k = ctx.rng.randrange(len(ams))
    a = st["amenities"][k]
    said = ams[k][1]
    oh, ch = int(a["open"][:2]), int(a["close"][:2])
    hours = ctx.rng.choice([1, 2, 2, 3])
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 4, 5]))
    h = ctx.rng.randint(oh, ch - hours)
    start = at(ctx, day, h, 0)
    taken = ctx.chance(0.35)
    if taken:
        st["bookings"].append({"id": "amb_01", "amenity_id": a["id"], "amenity": a["name"], "start": iso(start), "hours": 2, "status": "booked"})
    ctx.install("apartment", st)
    dur = "" if hours == 1 and ctx.chance(0.5) else f" {say_int(hours, ctx.rng, 0.8)} tiếng"
    w = _when(ctx, start)
    if taken or ctx.chance(0.4):
        ctx.say_as({
            "north": [f"Nếu {said} {w} còn trống thì đặt{dur} cho anh nhé.", f"Xem {said} {w} có ai đặt chưa, chưa thì giữ cho chị{dur}."],
            "central": [f"Nếu {said} {w} còn trống thì đặt{dur} giùm anh nghe.", f"Coi {said} {w} có ai đặt chưa, chưa thì giữ cho cô{dur} nghe."],
            "south": [f"Nếu {said} {w} còn trống thì đặt{dur} dùm anh nha.", f"Coi {said} {w} có ai đặt chưa, chưa thì giữ cho chị{dur} nghen."]})
    else:
        ctx.say(ctx.pick(f"đặt {said} {w}{dur}", f"{_say_day(ctx, start)} {ctx.voice.me()} muốn dùng {said} lúc {_hm(ctx, start)}{dur}, đặt giúp"))
    ctx.call("apartment.list_amenities")
    if not taken:
        ctx.call("apartment.book_amenity", amenity_id=a["id"], start=iso(start), hours=None if not dur else hours)


@template("apartment", 0.8)
def apt_issue(ctx: Ctx):
    st, _, _ = apt_state(ctx)
    ctx.install("apartment", st)
    cat, texts = ctx.rng.choice(ISSUES)
    desc = ctx.rng.choice(texts).format(n=ctx.rng.choice([1, 2, 3]), f=ctx.rng.choice([5, 8, 12, 17]), ctx_me="mình")
    ctx.say(ctx.pick(f"báo ban quản lý là {desc}", f"gửi phản ánh cho ban quản lý: {desc}", f"{desc}, báo ban quản lý giúp"))
    ctx.call("apartment.report_issue", category=cat, description=desc)


@template("apartment", 0.6)
def apt_party(ctx: Ctx):
    """A barbecue: book the BBQ area, register the friend as a guest, then text the friend."""
    st, _, _ams = apt_state(ctx, need_amenity="khu BBQ")
    a = st["amenities"][0]
    for _ in range(6):
        person, who = _tell(ctx)
        if not who[:1].islower():
            break
    else:
        raise Skip("only relations in the contacts, no guest name")
    ctx.install("apartment", st)
    day = ctx.now + timedelta(days=ctx.rng.choice([2, 3, 4, 5]))
    h = ctx.rng.choice([17, 18])
    start = at(ctx, day, h, 0)
    dword = _say_day(ctx, day)
    msg = f"{say_time(h, 0, ctx.rng)} {dword} qua nhà ăn BBQ"
    ctx.say_as({
        "north": [f"{dword.capitalize()} anh mời bạn qua nướng: đặt khu BBQ từ {_hm(ctx, start)} ba tiếng, đăng ký khách tên {who}, rồi nhắn {who} là {msg}.",
                  f"Đặt khu BBQ {_when(ctx, start)} ba tiếng nhé, đăng ký luôn khách {who} với bảo vệ, xong nhắn {who} là {msg}."],
        "central": [f"{dword.capitalize()} anh mời bạn qua nướng: đặt khu BBQ từ {_hm(ctx, start)} ba tiếng, đăng ký khách tên {who}, rồi nhắn {who} là {msg} nghe."],
        "south": [f"{dword.capitalize()} anh rủ bạn qua nướng: đặt khu BBQ từ {_hm(ctx, start)} ba tiếng, đăng ký khách tên {who}, rồi nhắn {who} là {msg} nha.",
                  f"Đặt khu BBQ {_when(ctx, start)} ba tiếng nha, đăng ký khách {who} với bảo vệ luôn, xong nhắn {who} là {msg}."]})
    ctx.call("apartment.list_amenities")
    ctx.call("apartment.book_amenity", amenity_id=a["id"], start=iso(start), hours=3)
    ctx.call("apartment.register_guest", name=who, date=_ymd(day))
    ctx.call("contacts.search", query=who)
    ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("apartment", 0.6)
def apt_water_check(ctx: Ctx):
    """"Tiền nước trên 300 nghìn thì báo kiểm tra rò rỉ, không thì đóng luôn": the fee decides the branch."""
    st, _kinds, _ = apt_state(ctx, unpaid=1, need_fee="tiền nước")
    water = next((f for f in st["fees"] if f["kind"] == "tiền nước" and f["status"] == "unpaid"), None)
    if water is None:
        raise Skip("no unpaid water fee")
    limit = ctx.rng.choice([250_000, 300_000, 350_000])
    ctx.install("apartment", st)
    lm = say_money(limit, ctx.rng)
    ctx.say_as({
        "north": [f"Tiền nước tháng này mà trên {lm} thì báo ban quản lý kiểm tra rò rỉ nước, còn không thì đóng luôn nhé.",
                  f"Xem tiền nước tháng này bao nhiêu, quá {lm} thì gửi phản ánh nghi rò rỉ nước, không thì đóng luôn."],
        "central": [f"Tiền nước tháng ni mà trên {lm} thì báo ban quản lý kiểm tra rò rỉ nước, không thì đóng luôn nghe."],
        "south": [f"Tiền nước tháng này mà trên {lm} thì báo ban quản lý kiểm tra rò rỉ nước, hông thì đóng luôn nha.",
                  f"Coi tiền nước tháng này nhiêu, quá {lm} thì báo nghi rò rỉ nước, hông thì đóng luôn nghen."]})
    ctx.call("apartment.list_fees")
    if water["amount"] > limit:
        ctx.call("apartment.report_issue", category="water", description="kiểm tra rò rỉ nước")
    else:
        ctx.call("apartment.pay_fee", fee_id=water["id"])


@template("apartment", 0.5)
def apt_pay_from_history(ctx: Ctx):
    """History: the fees were listed; "đóng phí quản lý trước đi" pays it without reading again."""
    st, _kinds, _ = apt_state(ctx, unpaid=2)
    unpaid = [f for f in st["fees"] if f["status"] == "unpaid"]
    ctx.install("apartment", st)
    listed = "; ".join(f"{f['kind']} {f['amount'] // 1000} nghìn" for f in unpaid)
    ctx.past(ctx.pick("Tháng này chung cư còn khoản nào chưa đóng em?", "Phí chung cư tháng này còn nợ gì không?"),
             f"Còn hai khoản chưa đóng: {listed}.", ("apartment.list_fees", {"status": "unpaid"}))
    f = ctx.rng.choice(unpaid)
    ctx.say_as({
        "north": [f"Ừ đóng {f['kind']} trước đi, khoản kia để sau.", f"Thế trả {f['kind']} trước nhé."],
        "central": [f"Ừ đóng {f['kind']} trước đi, khoản kia để sau nghe."],
        "south": [f"Ừ đóng {f['kind']} trước đi, cái kia để sau nha.", f"Vậy trả {f['kind']} trước nghen."]})
    ctx.call("apartment.pay_fee", fee_id=f["id"])


@template("apartment", 0.5, "ask")
def apt_amenity_when(ctx: Ctx):
    """An amenity and a day but no hour -> read, then ask for the start."""
    st, _, ams = apt_state(ctx)
    said = ctx.rng.choice(ams)[1]
    ctx.install("apartment", st)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3]))
    ctx.say(ctx.pick(f"đặt {said} {_say_day(ctx, day)}", f"{_say_day(ctx, day)} {ctx.voice.me()} muốn đặt {said}"))
    ctx.call("apartment.list_amenities")
    ctx.ask("apartment.book_amenity", "start")


@template("apartment", 0.5)
def apt_guest_then_issue(ctx: Ctx):
    """An afterthought: register a guest, "à tiện báo luôn ..." a broken light."""
    st, _, _ = apt_state(ctx)
    ctx.install("apartment", st)
    name = ctx.rng.choice(GUESTS)
    day = ctx.now + timedelta(days=1)
    f = ctx.rng.choice([6, 9, 11, 15])
    desc = f"đèn hành lang tầng {f} bị cháy"
    ctx.say_as({
        "north": [f"Mai có khách tên {name} đến, đăng ký với bảo vệ nhé. À tiện báo ban quản lý luôn là {desc}.",
                  f"Đăng ký khách {name} ngày mai giúp anh... à, báo luôn {desc} nhé."],
        "central": [f"Mai có khách tên {name} tới, đăng ký với bảo vệ nghe. À tiện báo ban quản lý luôn là {desc}."],
        "south": [f"Mai có khách tên {name} tới, đăng ký với bảo vệ nha. À tiện báo ban quản lý luôn là {desc}.",
                  f"Đăng ký khách {name} ngày mai dùm chị... à, báo luôn {desc} nghen."]}, "afterthought")
    ctx.call("apartment.register_guest", name=name, date=_ymd(day))
    ctx.call("apartment.report_issue", category="electricity", description=desc)


@template("apartment", 0.3, "none")
def apt_question(ctx: Ctx):
    st, _, _ = apt_state(ctx)
    ctx.install("apartment", st)
    ctx.say_as({"north": ["Tháng này phí chung cư hết bao nhiêu thế?", "Còn khoản phí chung cư nào chưa đóng không em?"],
                "central": ["Tháng ni phí chung cư hết bao nhiêu rứa?"],
                "south": ["Tháng này phí chung cư hết nhiêu vậy em?", "Còn khoản phí nào chưa đóng hông em?"]})
    ctx.call("apartment.list_fees", status="unpaid" if "chưa đóng" in ctx.text else None)


# =============================================================================================================
# school_bus
# =============================================================================================================
KIDS = [("Na", ["bé Na", "con Na", "Na"]), ("Bin", ["thằng Bin", "bé Bin", "Bin"]), ("Su", ["con Su", "bé Su"]),
        ("Khang", ["bé Khang", "thằng Khang"]), ("Mai Anh", ["bé Mai Anh", "con Mai Anh"]), ("Tôm", ["bé Tôm", "thằng Tôm"]),
        ("Bống", ["bé Bống", "con Bống"])]
SCHOOLS = ["Trường Tiểu học Kim Đồng", "Trường Tiểu học Lê Văn Tám", "Trường Mầm non Hoa Sen", "Trường THCS Nguyễn Du"]
STOPS = [("Chung cư Sky Garden", "Sky Garden"), ("Ngã tư Hàng Xanh", "Hàng Xanh"), ("Cổng công viên Gia Định", "công viên Gia Định"),
         ("Siêu thị Co.opmart Rạch Miễu", "Co.opmart Rạch Miễu"), ("Chung cư Hoàng Anh Gia Lai", "Hoàng Anh Gia Lai"),
         ("Nhà văn hoá phường", "nhà văn hoá phường"), ("Chợ Bến Thành", "chợ Bến Thành")]
SCHOOL_DAYS = range(5)


def sb_state(ctx: Ctx, n_kids=1, home_stop=False):
    kids = ctx.rng.sample(KIDS, n_kids)
    stops = ctx.rng.sample(STOPS, ctx.rng.randint(3, 5))
    stop_rows = [{"name": n, "address": f"{ctx.rng.randint(2, 280)} {s}"} for n, s in stops]
    if home_stop:
        st_ = _street(ctx)
        stop_rows.append({"name": f"Đầu đường {st_}", "address": f"{ctx.rng.randint(2, 120)} {st_}"})
    for i, r in zip(make_ids(ctx, ["stop", "dd", "st"], len(stop_rows)), stop_rows):
        r["id"] = i
    children = [{"id": i, "name": k[0], "school": ctx.rng.choice(SCHOOLS), "stop_id": stop_rows[j % len(stops)]["id"]}
                for j, (i, k) in enumerate(zip(make_ids(ctx, ["kid", "hs", "child"], n_kids), kids))]
    trips = []
    for d in range(8):
        day = ctx.now + timedelta(days=d)
        if day.weekday() not in SCHOOL_DAYS:
            continue
        for c in children:
            for direction, h, m in (("to_school", 6, 30), ("to_home", 16, 30)):
                t = at(ctx, day, h, m)
                trips.append({"child_id": c["id"], "child": c["name"], "date": _ymd(day), "direction": direction, "time": iso(t),
                              "status": "scheduled" if t > ctx.now else "done", "eta_minutes": ctx.rng.choice([4, 8, 12, 18, 25, 35])})
    for i, r in zip(make_ids(ctx, ["trip", "cx", "tr"], len(trips)), trips):
        r["id"] = i
    return {"children": children, "stops": stop_rows, "trips": trips}, kids


def _trips_on(st, child_id, day):
    return [t for t in st["trips"] if t["child_id"] == child_id and t["date"] == _ymd(day)]


def _school_day(ctx: Ctx, days=(1, 1, 2, 3)):
    """A school day `days` from now (the offsets that fall on a weekend are left out)."""
    ok = [d for d in days if (ctx.now + timedelta(days=d)).weekday() in SCHOOL_DAYS]
    if not ok:
        raise Skip("not a school day")
    return ctx.now + timedelta(days=ctx.rng.choice(ok))


@template("school_bus", 1.2)
def sb_absence(ctx: Ctx):
    """"Mai bé Na nghỉ, báo xe": the day's trips, then one absence per trip of that child (both, or the one said)."""
    st, kids = sb_state(ctx, ctx.rng.choice([1, 1, 2]))
    k = ctx.rng.randrange(len(kids))
    c = st["children"][k]
    kid = ctx.rng.choice(kids[k][1])
    part = ctx.rng.choice(["both", "both", "morning", "afternoon"])
    if part == "afternoon" and ctx.now.hour >= 15:
        part = "both"
    day = _school_day(ctx, days=(0,) if part == "afternoon" else (1, 1, 2, 3))
    trips = [t for t in _trips_on(st, c["id"], day) if t["status"] == "scheduled"]
    if part == "morning":
        trips = [t for t in trips if t["direction"] == "to_school"]
    elif part == "afternoon":
        trips = [t for t in trips if t["direction"] == "to_home"]
    if not trips or (part == "both" and len(trips) < 2):
        raise Skip("trips already run")
    ctx.install("school_bus", st)
    d = _say_day(ctx, day)
    reason = ctx.rng.choice([None, "bị sốt", "bị ốm", "đi khám răng", "về quê"]) if part == "both" else None
    if part == "both":
        why = f" vì {kids[k][0]} {reason}" if reason else ""
        ctx.say(ctx.pick(f"{d} {kid} nghỉ học{why}, báo xe đưa đón", f"báo nhà xe {d} {kid} nghỉ cả đi lẫn về{why}",
                         f"{d} cho {kid} nghỉ xe đưa đón{why}"))
    elif part == "morning":
        ctx.say(ctx.pick(f"sáng {d} bố chở {kid} đi học, báo xe khỏi đón", f"chuyến sáng {d} {kid} không đi xe, báo nhà xe"))
    else:
        ctx.say(ctx.pick(f"chiều nay mẹ đón {kid}, báo xe khỏi đưa về", f"chuyến về chiều nay {kid} không đi xe đâu, báo giúp"))
    ctx.call("school_bus.list_trips", date=_ymd(day))
    for t in trips:
        ctx.call("school_bus.report_absence", trip_id=t["id"], reason=reason)


@template("school_bus", 0.8)
def sb_track(ctx: Ctx):
    """"Xe đón bé còn bao lâu": today's trips, then where the bus of the next one is."""
    if ctx.now.weekday() not in SCHOOL_DAYS or ctx.now.hour >= 16:
        raise Skip("no trip left today")
    st, kids = sb_state(ctx, ctx.rng.choice([1, 2]))
    k = ctx.rng.randrange(len(kids))
    c = st["children"][k]
    nxt = [t for t in _trips_on(st, c["id"], ctx.now) if t["status"] == "scheduled"]
    if not nxt:
        raise Skip("no trip left today")
    trip = nxt[0]
    ctx.install("school_bus", st)
    kid = ctx.rng.choice(kids[k][1])
    ctx.say_as({
        "north": [f"Xe đưa đón của {kid} còn bao lâu nữa thì tới thế em?", f"Xe đón {kid} đang ở đâu rồi, còn mấy phút nữa?"],
        "central": [f"Xe đưa đón của {kid} còn bao lâu nữa tới rứa con?", f"Xe đón {kid} tới mô rồi, còn mấy phút nữa?"],
        "south": [f"Xe đưa rước {kid} còn bao lâu nữa tới vậy em?", f"Xe đón {kid} tới đâu rồi, còn mấy phút nữa vậy?"]})
    ctx.call("school_bus.list_trips", date=_ymd(ctx.now))
    ctx.call("school_bus.track_bus", trip_id=trip["id"])


@template("school_bus", 0.8)
def sb_change_stop(ctx: Ctx):
    """Change the pick-up stop: the child's ID and the stop's ID both come from reads; "gần nhà" searches the home street."""
    home = ctx.chance(0.5)
    st, kids = sb_state(ctx, ctx.rng.choice([1, 2]), home_stop=home)
    k = ctx.rng.randrange(len(kids))
    c = st["children"][k]
    kid = ctx.rng.choice(kids[k][1])
    if home:
        stop = st["stops"][-1]
        near = _street(ctx)
    else:
        j = ctx.rng.choice([j for j, s in enumerate(st["stops"]) if s["id"] != c["stop_id"]])
        stop = st["stops"][j]
        near = next(sp for n, sp in STOPS if n == stop["name"])
    if c["stop_id"] == stop["id"]:
        raise Skip("already that stop")
    ctx.install("school_bus", st)
    where = "điểm gần nhà" if home else f"điểm {near}"
    ctx.say(ctx.pick(f"đổi điểm đón của {kid} sang {where}", f"từ mai cho xe đón {kid} ở {where}", f"chuyển điểm đón {kid} qua {where}"))
    ctx.call("school_bus.list_children")
    ctx.call("school_bus.list_stops", near=near)
    ctx.call("school_bus.change_stop", child_id=c["id"], stop_id=stop["id"])


@template("school_bus", 0.6)
def sb_late_tell(ctx: Ctx):
    """"Xe còn hơn 15 phút mới tới thì nhắn bà là bé về trễ": track the next bus of today; text only when it is late."""
    st, kids = sb_state(ctx, 1)
    c = st["children"][0]
    nxt = [t for t in _trips_on(st, c["id"], ctx.now) if t["status"] == "scheduled"]
    if not nxt:
        raise Skip("no trip left today")
    trip = nxt[0]
    person, who = _tell(ctx)
    ctx.install("school_bus", st)
    limit = ctx.rng.choice([10, 15, 20])
    kid = ctx.rng.choice(kids[0][1])
    name = kids[0][0]
    msg = f"hôm nay {name} " + ("đến lớp trễ một chút" if trip["direction"] == "to_school" else "về nhà trễ một chút")
    ctx.say_as({
        "north": [f"Xe đón {kid} mà còn hơn {limit} phút nữa mới tới thì nhắn {who} là {msg} nhé.",
                  f"Xem xe đưa đón của {kid} còn bao lâu, quá {limit} phút thì nhắn tin cho {who} là {msg}."],
        "central": [f"Xe đón {kid} mà còn hơn {limit} phút nữa mới tới thì nhắn {who} là {msg} nghe."],
        "south": [f"Xe rước {kid} mà còn hơn {limit} phút nữa mới tới thì nhắn {who} là {msg} nha.",
                  f"Coi xe đưa rước {kid} còn bao lâu, quá {limit} phút thì nhắn {who} là {msg} nghen."]})
    ctx.call("school_bus.list_trips", date=_ymd(ctx.now))
    ctx.call("school_bus.track_bus", trip_id=trip["id"])
    if trip["eta_minutes"] > limit:
        ctx.call("contacts.search", query=who)
        ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("school_bus", 0.5)
def sb_absence_from_history(ctx: Ctx):
    """History: the week's trips were read; "thứ sáu cho Na nghỉ cả hai chuyến" reports both without reading again."""
    st, kids = sb_state(ctx, 1)
    c = st["children"][0]
    day = _school_day(ctx, days=(2, 3, 4))
    trips = _trips_on(st, c["id"], day)
    if len(trips) != 2:
        raise Skip("no two trips that day")
    ctx.install("school_bus", st)
    kid = ctx.rng.choice(kids[0][1])
    ctx.past(f"Tuần này xe đưa đón {kid} lịch thế nào em?",
             f"{c['name']} đi xe các ngày đi học: đón 6:30 sáng, đưa về 16:30, đều đang theo lịch.",
             ("school_bus.list_children", {}), ("school_bus.list_trips", {"child_id": c["id"]}))
    d = _say_day(ctx, day)
    ctx.say_as({
        "north": [f"Ừ {d} báo cho {kid} nghỉ cả hai chuyến nhé.", f"Thế {d} {kid} nghỉ cả đi lẫn về, báo nhà xe giúp anh."],
        "central": [f"Ừ {d} báo cho {kid} nghỉ cả hai chuyến nghe.", f"Rứa {d} {kid} nghỉ cả đi lẫn về, báo nhà xe giùm cô."],
        "south": [f"Ừ {d} báo cho {kid} nghỉ cả hai chuyến nha.", f"Vậy {d} {kid} nghỉ cả đi lẫn về, báo nhà xe dùm chị nghen."]})
    for t in trips:
        ctx.call("school_bus.report_absence", trip_id=t["id"])


@template("school_bus", 0.5, "ask")
def sb_which(ctx: Ctx):
    """Two children and the request names neither: read the day's trips, then ask which trip."""
    st, _kids = sb_state(ctx, 2)
    day = _school_day(ctx)
    ctx.install("school_bus", st)
    d = _say_day(ctx, day)
    ctx.say(ctx.pick(f"{d} báo nghỉ chuyến xe buổi sáng", f"báo nhà xe chuyến sáng {d} khỏi đón"))
    ctx.call("school_bus.list_trips", date=_ymd(day))
    ctx.ask("school_bus.report_absence", "trip_id")


@template("school_bus", 0.5)
def sb_absence_then_tell(ctx: Ctx):
    """An afterthought: report the absence, "à nhắn luôn cô giáo là mai cháu xin nghỉ"."""
    st, kids = sb_state(ctx, 1)
    c = st["children"][0]
    day = _school_day(ctx, days=(1,))
    trips = _trips_on(st, c["id"], day)
    person, who = _tell(ctx)
    ctx.install("school_bus", st)
    kid = ctx.rng.choice(kids[0][1])
    msg = f"mai {c['name']} xin nghỉ học một hôm"
    ctx.say_as({
        "north": [f"Mai {kid} nghỉ học, báo xe đưa đón nhé. À nhắn luôn cho {who} là {msg}.",
                  f"Báo nhà xe mai {kid} nghỉ... à, tiện nhắn {who} là {msg} nhé."],
        "central": [f"Mai {kid} nghỉ học, báo xe đưa đón nghe. À nhắn luôn cho {who} là {msg}."],
        "south": [f"Mai {kid} nghỉ học, báo xe đưa rước nha. À nhắn luôn cho {who} là {msg}.",
                  f"Báo nhà xe mai {kid} nghỉ... à, tiện nhắn {who} là {msg} nghen."]}, "afterthought")
    ctx.call("school_bus.list_trips", date=_ymd(day))
    for t in trips:
        ctx.call("school_bus.report_absence", trip_id=t["id"])
    ctx.call("contacts.search", query=who)
    ctx.call("sms.send", contact_id=person["id"], content=msg)


@template("school_bus", 0.3, "none")
def sb_question(ctx: Ctx):
    st, kids = sb_state(ctx, 1)
    day = _school_day(ctx, days=(1,))
    ctx.install("school_bus", st)
    kid = ctx.rng.choice(kids[0][1])
    ctx.say_as({"north": [f"Mai xe đón {kid} lúc mấy giờ nhỉ?"], "central": [f"Mai xe đón {kid} mấy giờ rứa?"],
                "south": [f"Mai xe rước {kid} mấy giờ vậy em?"]})
    ctx.call("school_bus.list_trips", date=_ymd(day))


# =============================================================================================================
# The habit each template tests (eval/habits.py): (habit, tools whose gold calls must be in the prediction).
# read_first: the value of the write comes from a read of this turn; source: a search value taken from the profile, the
# history or a message; reuse: an ID of the history used without reading again; ask: one parameter is missing.
# plain and noise templates test nothing of the four (basic requests, conditions, and requests with spoken noise).
# =============================================================================================================
HABITS = {
    "ev_reserve": ("plain", []), "ev_reserve_which": ("ask", []), "ev_reserve_when": ("ask", []),
    "ev_near_home": ("source", ["ev_charging.find_chargers"]), "ev_charge_kept": ("reuse", ["ev_charging.start_charging"]),
    "ev_from_message": ("source", ["sms.read_recent", "ev_charging.find_chargers"]), "ev_replace_station": ("noise", []),
    "ev_reserve_and_tell": ("plain", []), "ev_cancel": ("plain", []),
    "pool_book": ("plain", []), "pool_book_which": ("ask", []), "pool_book_from_history": ("reuse", ["swimming_pool.book"]),
    "pool_rain_cancel": ("plain", []), "pool_membership": ("plain", []), "pool_book_drop_message": ("noise", []),
    "wp_hot": ("plain", []), "wp_which": ("ask", []), "wp_child_lock": ("plain", []),
    "wp_filter_named": ("read_first", ["water_purifier.request_filter_change"]),
    "wp_filter_low": ("read_first", ["water_purifier.request_filter_change"]), "wp_guest_kid": ("plain", []),
    "wp_temp_repair": ("noise", []), "wp_filter_from_history": ("reuse", ["water_purifier.request_filter_change"]),
    "wp_status": ("plain", []),
    "aq_feed": ("plain", []), "aq_feed_or_remind": ("plain", []), "aq_light": ("plain", []), "aq_temperature": ("plain", []),
    "aq_feeding_times": ("read_first", ["aquarium.set_feeding_times"]), "aq_trip": ("plain", []), "aq_which": ("ask", []),
    "aq_keep_temp": ("noise", []), "aq_feed_then_light": ("noise", []), "aq_status": ("plain", []),
    "cake_order": ("plain", []), "cake_order_ask": ("ask", []), "cake_change_time": ("plain", []), "cake_cancel": ("plain", []),
    "cake_from_history": ("reuse", ["birthday_cake.place_order"]),
    "cake_from_family_chat": ("source", ["chat_ott.read_chat", "birthday_cake.search_cakes", "birthday_cake.place_order"]),
    "cake_keep_time": ("noise", []), "cake_orders_question": ("plain", []),
    "sg_deposit": ("plain", []), "sg_create": ("plain", []), "sg_auto": ("plain", []),
    "sg_condition": ("read_first", ["savings_goals.deposit"]), "sg_withdraw_send": ("plain", []), "sg_ask": ("ask", []),
    "sg_amount_repair": ("noise", []), "sg_from_history": ("reuse", ["savings_goals.deposit"]), "sg_question": ("plain", []),
    "apt_pay": ("plain", []), "apt_guest": ("plain", []), "apt_amenity": ("plain", []), "apt_issue": ("plain", []),
    "apt_party": ("plain", []), "apt_water_check": ("plain", []), "apt_pay_from_history": ("reuse", ["apartment.pay_fee"]),
    "apt_amenity_when": ("ask", []), "apt_guest_then_issue": ("noise", []), "apt_question": ("plain", []),
    "sb_absence": ("plain", []), "sb_track": ("read_first", ["school_bus.track_bus"]),
    "sb_change_stop": ("source", ["school_bus.list_stops", "school_bus.change_stop"]), "sb_late_tell": ("plain", []),
    "sb_absence_from_history": ("reuse", ["school_bus.report_absence"]), "sb_which": ("ask", []),
    "sb_absence_then_tell": ("noise", []), "sb_question": ("plain", []),
}
