"""Scenario templates for the second batch of invented apps (step C): bookings and paid services
(cinema, home_repair, house_cleaning, salon_spa, court_booking, pharmacy, courier, marketplace, insurance)."""
from __future__ import annotations

from datetime import datetime, timedelta

from . import Ctx, Skip, template
from .common import at, contact, make_ids, messenger, spoken_name
from .vi import iso, say_day, say_int, say_money, say_time


def _ymd(d) -> str:
    return d.strftime("%Y-%m-%d")


def _hm(s: str) -> tuple[int, int]:
    t = datetime.fromisoformat(s)
    return t.hour, t.minute


# -- cinema ---------------------------------------------------------------------------------------------------
MOVIES = [("Lật Mặt 8: Vòng Tay Nắng", "hành động", "Lật Mặt 8"), ("Doraemon: Nobita và bản giao hưởng địa cầu", "hoạt hình", "Doraemon"),
          ("Mai", "tâm lý", "Mai"), ("Godzilla x Kong", "hành động", "Godzilla"), ("Thám tử Kiên", "kinh dị", "Thám tử Kiên"),
          ("Inside Out 2", "hoạt hình", "Inside Out"), ("Nhà bà Nữ", "hài", "Nhà bà Nữ"), ("Đất rừng phương Nam", "phiêu lưu", "Đất rừng phương Nam"),
          ("Avatar: Lửa và Tro", "khoa học viễn tưởng", "Avatar")]
CINEMAS = ["CGV Vincom Bà Triệu", "Lotte Cinema Cộng Hòa", "BHD Star Phạm Hùng", "Galaxy Nguyễn Du", "CGV Aeon Tân Phú", "Beta Mỹ Đình"]
TIMES = [(10, 0), (14, 30), (17, 45), (19, 0), (20, 15), (21, 30)]


def cinema_state(ctx: Ctx, n_tickets=0):
    picks = ctx.rng.sample(MOVIES, ctx.rng.randint(4, 6))
    if any(p[2] != q[2] and p[2] in q[0] for p in picks for q in picks):
        raise Skip("title inside another")
    mids = make_ids(ctx, ["mv", "phim", "m"], len(picks))
    movies = [{"id": i, "title": t, "genre": g, "minutes": ctx.rng.choice([95, 110, 125, 140]), "age_rating": ctx.pick("P", "T13", "T16")}
              for i, (t, g, _) in zip(mids, picks)]
    cinemas = ctx.rng.sample(CINEMAS, ctx.rng.choice([1, 2, 2, 3]))
    shows = []
    for m in movies:
        for off in (0, 1, 2):
            for cin in cinemas:
                for h, mi in ctx.rng.sample(TIMES, 3):
                    shows.append({"movie_id": m["id"], "cinema": cin, "start": iso(at(ctx, ctx.now + timedelta(days=off), h, mi)),
                                  "format": ctx.pick("2D", "2D", "3D", "IMAX"), "seats_left": ctx.rng.choice([0, 4, 20, 60]),
                                  "price": ctx.rng.choice([75000, 90000, 110000])})
    shows.sort(key=lambda s: (s["movie_id"], s["start"], s["cinema"]))
    for i, s in zip(make_ids(ctx, ["st", "sc", "show"], len(shows)), shows):
        s["id"] = i
    tickets = [{"id": f"tkt_{k + 1:02d}", "showtime_id": shows[k * 7]["id"], "quantity": 2, "seat_type": "standard", "total": 180000,
                "status": "paid"} for k in range(n_tickets)]
    return {"movies": movies, "showtimes": shows, "tickets": tickets}, picks, cinemas


def _pick_show(ctx: Ctx, st, movie_id, qty=1):
    options = [s for s in st["showtimes"] if s["movie_id"] == movie_id and s["seats_left"] >= qty and s["start"] > iso(ctx.now + timedelta(minutes=30))
               and s["start"][:10] <= _ymd(ctx.now + timedelta(days=1))]
    if not options:
        raise Skip("no show")
    s = ctx.rng.choice(options)
    if sum(x["start"] == s["start"] and x["movie_id"] == movie_id for x in st["showtimes"]) > 1 and len({x["cinema"] for x in st["showtimes"]}) == 1:
        raise Skip("same time twice")
    return s


@template("cinema", 1.4)
def cinema_book(ctx: Ctx):
    st, picks, cinemas = cinema_state(ctx)
    ctx.install("cinema", st)
    k = ctx.rng.randrange(len(picks))
    qty = ctx.rng.choice([1, 2, 2, 3, 4])
    s = _pick_show(ctx, st, st["movies"][k]["id"], qty)
    h, mi = _hm(s["start"])
    day = datetime.fromisoformat(s["start"])
    seat, seat_said = ctx.rng.choice([(None, ""), (None, ""), ("vip", " ghế VIP"), ("couple", " ghế đôi")]) if qty == 2 else \
        ctx.rng.choice([(None, ""), ("vip", " ghế VIP")])
    where = f" ở {s['cinema']}" if len(cinemas) > 1 else ctx.pick("", f" ở {s['cinema']}")
    when = f"suất {say_time(h, mi, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}"
    ctx.say(ctx.pick(f"đặt {say_int(qty, ctx.rng, 0.8)} vé{seat_said} phim {picks[k][2]} {when}{where}",
                     f"{say_day(ctx.now, day, ctx.rng)} đi xem {picks[k][2]}{where}, đặt {say_int(qty, ctx.rng, 0.8)} vé{seat_said} suất {say_time(h, mi, ctx.rng)}"))
    ctx.call("cinema.now_showing", query=picks[k][2])
    ctx.call("cinema.showtimes", movie_id=st["movies"][k]["id"], date=s["start"][:10], cinema=s["cinema"] if where else None)
    ctx.call("cinema.book", showtime_id=s["id"], quantity=qty, seat_type=seat)


@template("cinema", 0.7)
def cinema_list(ctx: Ctx):
    st, picks, _ = cinema_state(ctx)
    ctx.install("cinema", st)
    if ctx.chance(0.5):
        ctx.say(ctx.pick("rạp đang chiếu phim gì", "dạo này ngoài rạp có phim gì hay", "xem danh sách phim đang chiếu"))
        ctx.call("cinema.now_showing")
    else:
        genre = ctx.rng.choice(picks)[1]
        ctx.say(ctx.pick(f"có phim {genre} nào đang chiếu không", f"tìm phim {genre} ngoài rạp cho {ctx.voice.me()}"))
        ctx.call("cinema.now_showing", query=genre)


@template("cinema", 0.6)
def cinema_showtimes(ctx: Ctx):
    st, picks, _ = cinema_state(ctx)
    ctx.install("cinema", st)
    k = ctx.rng.randrange(len(picks))
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1]))
    ctx.say(ctx.pick(f"{say_day(ctx.now, day, ctx.rng)} phim {picks[k][2]} có suất mấy giờ", f"xem lịch chiếu {picks[k][2]} {say_day(ctx.now, day, ctx.rng)}"))
    ctx.call("cinema.now_showing", query=picks[k][2])
    ctx.call("cinema.showtimes", movie_id=st["movies"][k]["id"], date=_ymd(day))


@template("cinema", 0.5, "ask")
def cinema_book_ask(ctx: Ctx):
    st, picks, cinemas = cinema_state(ctx)
    if len(cinemas) > 1:
        raise Skip("several cinemas")
    ctx.install("cinema", st)
    k = ctx.rng.randrange(len(picks))
    s = _pick_show(ctx, st, st["movies"][k]["id"])
    h, mi = _hm(s["start"])
    day = datetime.fromisoformat(s["start"])
    ctx.say(ctx.pick(f"đặt vé phim {picks[k][2]} suất {say_time(h, mi, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}",
                     f"mua vé xem {picks[k][2]} {say_time(h, mi, ctx.rng)} {say_day(ctx.now, day, ctx.rng)} giúp {ctx.voice.me()}"))
    ctx.call("cinema.now_showing", query=picks[k][2])
    ctx.call("cinema.showtimes", movie_id=st["movies"][k]["id"], date=s["start"][:10])
    ctx.ask("cinema.book", "quantity")


@template("cinema", 0.4)
def cinema_cancel(ctx: Ctx):
    st, picks, _ = cinema_state(ctx, n_tickets=1)
    ctx.install("cinema", st)
    show = next(s for s in st["showtimes"] if s["id"] == st["tickets"][0]["showtime_id"])
    title = next(p[2] for p, m in zip(picks, st["movies"]) if m["id"] == show["movie_id"])
    ctx.say(ctx.pick(f"huỷ vé phim {title} đã đặt", f"{ctx.voice.me()} không đi xem {title} được nữa, huỷ vé đi"))
    ctx.call("cinema.my_tickets")
    ctx.call("cinema.cancel_ticket", ticket_id=st["tickets"][0]["id"])


@template("cinema", 0.5)
def cinema_book_and_tell(ctx: Ctx):
    st, picks, cinemas = cinema_state(ctx)
    if len(cinemas) > 1:
        raise Skip("several cinemas")
    ctx.install("cinema", st)
    who, send, verb = messenger(ctx)
    k = ctx.rng.randrange(len(picks))
    s = _pick_show(ctx, st, st["movies"][k]["id"], 2)
    h, mi = _hm(s["start"])
    day = datetime.fromisoformat(s["start"])
    when = f"{say_time(h, mi, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}"
    ctx.say(f"đặt hai vé phim {picks[k][2]} suất {when}, xong {verb} {who} là {say_time(h, mi, ctx.rng)} gặp ở rạp")
    ctx.call("cinema.now_showing", query=picks[k][2])
    ctx.call("cinema.showtimes", movie_id=st["movies"][k]["id"], date=s["start"][:10])
    ctx.call("cinema.book", showtime_id=s["id"], quantity=2)
    send(f"{h}:{mi:02d} gặp ở rạp xem {picks[k][2]} nhé")


# -- home_repair ----------------------------------------------------------------------------------------------
REPAIRS = {"aircon": [("Vệ sinh máy lạnh", 150000, "vệ sinh máy lạnh", "máy lạnh chảy nước"), ("Sửa máy lạnh không lạnh", 250000, "sửa máy lạnh", "máy lạnh không mát"),
                      ("Nạp gas máy lạnh", 350000, "nạp gas máy lạnh", "máy lạnh yếu")],
           "plumbing": [("Sửa vòi nước rò rỉ", 120000, "sửa vòi nước", "vòi nước trong bếp bị rỉ"), ("Thông tắc bồn cầu", 300000, "thông tắc bồn cầu", "bồn cầu bị nghẹt"),
                        ("Sửa máy bơm nước", 250000, "sửa máy bơm", "máy bơm kêu to mà không lên nước")],
           "electric": [("Sửa ổ điện, công tắc", 100000, "sửa ổ điện", "ổ điện phòng ngủ bị cháy"), ("Lắp đèn", 120000, "lắp đèn", "mới mua đèn trần"),
                        ("Kiểm tra chập điện", 200000, "kiểm tra chập điện", "nhà hay bị nhảy cầu dao")],
           "appliance": [("Sửa máy giặt", 250000, "sửa máy giặt", "máy giặt không vắt"), ("Sửa tủ lạnh", 300000, "sửa tủ lạnh", "tủ lạnh không đông đá"),
                         ("Sửa bếp từ", 250000, "sửa bếp từ", "bếp từ báo lỗi")],
           "locksmith": [("Mở khoá cửa", 200000, "mở khoá cửa", "quên chìa khoá ở trong nhà"), ("Thay ổ khoá", 350000, "thay ổ khoá", "ổ khoá cửa chính bị kẹt")]}


def repair_state(ctx: Ctx, n_req=0):
    services = []
    for cat, items in REPAIRS.items():
        for name, fee, _, _ in items:
            services.append({"name": name, "category": cat, "base_fee": fee})
    for i, s in zip(make_ids(ctx, ["sv", "rp", "dv"], len(services)), services):
        s["id"] = i
    reqs = [{"id": f"rep_{k + 1:02d}", "service_id": services[ctx.rng.randrange(len(services))]["id"],
             "time": iso(at(ctx, ctx.now + timedelta(days=1), 9)), "note": "", "status": "scheduled"} for k in range(n_req)]
    return {"services": services, "requests": reqs}


def _repair_time(ctx: Ctx):
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1, 2]))
    hour = ctx.rng.choice([8, 9, 10, 14, 15, 16, 18])
    t = at(ctx, day, hour)
    if t <= ctx.now + timedelta(hours=1):
        t += timedelta(days=1)
    return t


@template("home_repair", 1.4)
def repair_book(ctx: Ctx):
    st = repair_state(ctx)
    ctx.install("home_repair", st)
    cat = ctx.rng.choice(list(REPAIRS))
    k = ctx.rng.randrange(len(REPAIRS[cat]))
    name, _, said, problem = REPAIRS[cat][k]
    service = next(s for s in st["services"] if s["name"] == name)
    t = _repair_time(ctx)
    when = f"{say_time(t.hour, 0, ctx.rng)} {say_day(ctx.now, t, ctx.rng)}"
    with_note = ctx.chance(0.6)
    ctx.say(ctx.pick(f"{problem}, gọi thợ {said} tới nhà lúc {when}" if with_note else f"đặt thợ {said} tới nhà lúc {when}",
                     f"đặt thợ {said} {when}" + (f", {problem}" if with_note else "")))
    ctx.call("home_repair.list_services", category=cat)
    ctx.call("home_repair.book_repair", service_id=service["id"], time=iso(t), note=problem if with_note else None)


@template("home_repair", 0.5, "ask")
def repair_book_ask(ctx: Ctx):
    ctx.install("home_repair", repair_state(ctx))
    cat = ctx.rng.choice(list(REPAIRS))
    _, _, said, problem = ctx.rng.choice(REPAIRS[cat])
    ctx.say(ctx.pick(f"{problem}, gọi thợ {said} tới nhà giúp {ctx.voice.me()}", f"đặt thợ {said} tới nhà"))
    ctx.call("home_repair.list_services", category=cat)
    ctx.ask("home_repair.book_repair", "time")


@template("home_repair", 0.4)
def repair_list(ctx: Ctx):
    ctx.install("home_repair", repair_state(ctx))
    cat, said = ctx.rng.choice([("electric", "sửa điện"), ("plumbing", "sửa ống nước"), ("aircon", "điện lạnh"), ("appliance", "sửa đồ gia dụng"),
                                ("locksmith", "sửa khoá")])
    ctx.say(ctx.pick(f"có những dịch vụ {said} nào, giá bao nhiêu", f"xem bảng giá thợ {said}"))
    ctx.call("home_repair.list_services", category=cat)


@template("home_repair", 0.5)
def repair_cancel(ctx: Ctx):
    st = repair_state(ctx, n_req=1)
    ctx.install("home_repair", st)
    name = next(s["name"] for s in st["services"] if s["id"] == st["requests"][0]["service_id"])
    ctx.say(ctx.pick(f"huỷ lịch thợ {name.lower()} ngày mai", "tự sửa được rồi, huỷ lịch đặt thợ đi"))
    ctx.call("home_repair.my_requests")
    ctx.call("home_repair.cancel_request", request_id=st["requests"][0]["id"])


# -- house_cleaning -------------------------------------------------------------------------------------------
CLEANING = [("cleaning", ["dọn nhà", "dọn dẹp nhà cửa", "lau dọn nhà"]), ("cooking", ["nấu cơm", "nấu ăn"]),
            ("deep_cleaning", ["tổng vệ sinh nhà", "tổng vệ sinh"])]
NOTES = {"cleaning": ["nhà có mèo", "lau kỹ cửa kính", "mang theo máy hút bụi", "chìa khoá gửi bảo vệ"],
         "cooking": ["nấu cho bốn người", "nấu ít cay", "nhà có người ăn chay"], "deep_cleaning": ["lau kỹ cửa kính", "nhà mới sơn lại"]}


def cleaning_state(ctx: Ctx, booked=0, done=0):
    bookings = []
    for k in range(booked):
        bookings.append({"start": iso(at(ctx, ctx.now + timedelta(days=k + 1), 8)), "hours": 3, "service": "cleaning", "note": "",
                         "helper": None, "status": "booked", "stars": None})
    for k in range(done):
        bookings.append({"start": iso(at(ctx, ctx.now - timedelta(days=k + 1), 14)), "hours": 2, "service": "cleaning", "note": "",
                         "helper": ctx.pick("chị Hằng", "cô Năm", "chị Thuý"), "status": "done", "stars": None})
    for i, b in zip(make_ids(ctx, ["hc", "gv", "bk"], len(bookings)), bookings):
        b["id"] = i
    return {"bookings": bookings}


@template("house_cleaning", 1.3)
def cleaning_book(ctx: Ctx):
    ctx.install("house_cleaning", cleaning_state(ctx))
    service, words = ctx.rng.choice(CLEANING)
    explicit = ctx.chance(0.75)
    hours = ctx.rng.choice([2, 2, 3, 3, 4])
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 5]))
    hour = ctx.rng.choice([7, 8, 9, 14, 15])
    start = at(ctx, day, hour)
    note = ctx.pick(None, None, None, *NOTES[service])
    what = ctx.rng.choice(words) if explicit else ""
    tail = f", {note}" if note else ""
    ctx.say(ctx.pick(f"đặt giúp việc {what} {say_int(hours, ctx.rng, 0.8)} tiếng lúc {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}{tail}",
                     f"{say_day(ctx.now, day, ctx.rng)} {say_time(hour, 0, ctx.rng)} đặt người tới {what or 'giúp việc'} {say_int(hours, ctx.rng, 0.8)} tiếng{tail}")
            .replace("  ", " "))
    ctx.call("house_cleaning.book", start=iso(start), hours=hours, service=service if explicit else None, note=note)


@template("house_cleaning", 0.5, "ask")
def cleaning_book_ask(ctx: Ctx):
    ctx.install("house_cleaning", cleaning_state(ctx))
    service, words = ctx.rng.choice(CLEANING)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2]))
    hour = ctx.rng.choice([8, 9, 14])
    ctx.say(ctx.pick(f"đặt người {ctx.rng.choice(words)} lúc {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}",
                     f"{say_day(ctx.now, day, ctx.rng)} {say_time(hour, 0, ctx.rng)} gọi giúp việc tới {ctx.rng.choice(words)}"))
    ctx.ask("house_cleaning.book", "hours")


@template("house_cleaning", 0.5)
def cleaning_cancel(ctx: Ctx):
    st = cleaning_state(ctx, booked=1, done=ctx.rng.choice([0, 1]))
    ctx.install("house_cleaning", st)
    b = next(x for x in st["bookings"] if x["status"] == "booked")
    ctx.say(ctx.pick(f"huỷ lịch giúp việc {say_day(ctx.now, datetime.fromisoformat(b['start']), ctx.rng)}", "nhà có việc, huỷ lịch dọn nhà sắp tới đi"))
    ctx.call("house_cleaning.my_bookings")
    ctx.call("house_cleaning.cancel", booking_id=b["id"])


@template("house_cleaning", 0.5)
def cleaning_rate(ctx: Ctx):
    st = cleaning_state(ctx, booked=ctx.rng.choice([0, 1]), done=1)
    ctx.install("house_cleaning", st)
    b = next(x for x in st["bookings"] if x["status"] == "done")
    stars = ctx.rng.choice([5, 5, 4, 3])
    praise = {5: "làm sạch sẽ lắm", 4: "làm cũng ổn", 3: "làm hơi ẩu"}[stars]
    ctx.say(ctx.pick(f"{b['helper']} hôm qua {praise}, đánh giá {say_int(stars, ctx.rng, 0.7)} sao", f"chấm {stars} sao cho lần giúp việc hôm qua"))
    ctx.call("house_cleaning.my_bookings")
    ctx.call("house_cleaning.rate_helper", booking_id=b["id"], stars=stars)


# -- salon_spa ------------------------------------------------------------------------------------------------
SALONS = [("30Shine", "hair"), ("Tóc Xinh", "hair"), ("Minh Long Hair Salon", "hair"), ("Nail Xinh", "nail"), ("Nail Box", "nail"),
          ("Lavender Spa", "spa"), ("Mộc Spa", "spa")]
SALON_AREAS = ["Cầu Giấy", "Quận 3", "Bình Thạnh", "Hai Bà Trưng", "Thủ Đức", "Hải Châu"]
SALON_SERVICES = {"hair": [("Cắt tóc nam", 100000, 30, "cắt tóc"), ("Gội đầu massage", 80000, 30, "gội đầu"), ("Uốn tóc", 600000, 120, "uốn tóc"),
                           ("Nhuộm tóc", 500000, 90, "nhuộm tóc")],
                  "nail": [("Sơn gel", 150000, 45, "sơn gel"), ("Làm móng tay", 120000, 40, "làm móng tay"), ("Đắp móng", 350000, 90, "đắp móng")],
                  "spa": [("Massage body 60 phút", 400000, 60, "massage body"), ("Chăm sóc da mặt", 350000, 60, "chăm sóc da mặt"),
                          ("Xông hơi", 200000, 45, "xông hơi")]}


def salon_state(ctx: Ctx, n_apt=0):
    picks = ctx.rng.sample(SALONS, ctx.rng.randint(3, 6))
    salons = [{"id": i, "name": n, "kind": k, "area": ctx.rng.choice(SALON_AREAS)} for i, (n, k) in zip(make_ids(ctx, ["sl", "salon", "s"], len(picks)), picks)]
    services = []
    for s in salons:
        for name, price, minutes, _ in ctx.rng.sample(SALON_SERVICES[s["kind"]], ctx.rng.randint(2, len(SALON_SERVICES[s["kind"]]))):
            services.append({"salon_id": s["id"], "name": name, "price": price, "minutes": minutes})
    for i, x in zip(make_ids(ctx, ["svc", "dv"], len(services)), services):
        x["id"] = i
    apts = [{"id": f"sal_{k + 1:02d}", "salon_id": services[k]["salon_id"], "service_id": services[k]["id"],
             "time": iso(at(ctx, ctx.now + timedelta(days=1), 17)), "status": "booked"} for k in range(n_apt)]
    return {"salons": salons, "services": services, "appointments": apts}


def _salon_slot(ctx: Ctx):
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1, 2, 3]))
    hour, minute = ctx.rng.choice([(9, 0), (10, 30), (14, 0), (17, 0), (18, 30), (19, 0)])
    t = at(ctx, day, hour, minute)
    return t if t > ctx.now + timedelta(hours=1) else t + timedelta(days=1)


@template("salon_spa", 1.4)
def salon_book(ctx: Ctx):
    st = salon_state(ctx)
    ctx.install("salon_spa", st)
    svc = ctx.rng.choice(st["services"])
    salon = next(s for s in st["salons"] if s["id"] == svc["salon_id"])
    said = next(x[3] for x in SALON_SERVICES[salon["kind"]] if x[0] == svc["name"])
    t = _salon_slot(ctx)
    when = f"{say_time(t.hour, t.minute, ctx.rng)} {say_day(ctx.now, t, ctx.rng)}"
    ctx.say(ctx.pick(f"đặt lịch {said} ở {salon['name']} lúc {when}", f"{when} {ctx.voice.me()} đi {said}, đặt lịch ở {salon['name']}",
                     f"book lịch {said} {salon['name']} {when}"))
    ctx.call("salon_spa.search_salons", query=salon["name"])
    ctx.call("salon_spa.list_services", salon_id=salon["id"])
    ctx.call("salon_spa.book", salon_id=salon["id"], service_id=svc["id"], time=iso(t))


@template("salon_spa", 0.5, "ask")
def salon_book_ask(ctx: Ctx):
    st = salon_state(ctx)
    ctx.install("salon_spa", st)
    svc = ctx.rng.choice(st["services"])
    salon = next(s for s in st["salons"] if s["id"] == svc["salon_id"])
    said = next(x[3] for x in SALON_SERVICES[salon["kind"]] if x[0] == svc["name"])
    ctx.say(ctx.pick(f"đặt lịch {said} ở {salon['name']} giúp {ctx.voice.me()}", f"hẹn {salon['name']} {said} cho {ctx.voice.me()}"))
    ctx.call("salon_spa.search_salons", query=salon["name"])
    ctx.call("salon_spa.list_services", salon_id=salon["id"])
    ctx.ask("salon_spa.book", "time")


@template("salon_spa", 0.5)
def salon_search(ctx: Ctx):
    st = salon_state(ctx)
    ctx.install("salon_spa", st)
    s = ctx.rng.choice(st["salons"])
    kind = {"hair": ctx.pick("cắt tóc", "salon tóc"), "nail": "nail", "spa": "spa"}[s["kind"]]
    query = {"cắt tóc": "hair", "salon tóc": "hair"}.get(kind, kind)
    ctx.say(ctx.pick(f"gần {s['area']} có tiệm {kind} nào", f"tìm tiệm {kind} ở {s['area']}"))
    ctx.call("salon_spa.search_salons", query=query, near=s["area"])


@template("salon_spa", 0.4)
def salon_cancel(ctx: Ctx):
    st = salon_state(ctx, n_apt=1)
    ctx.install("salon_spa", st)
    name = next(s["name"] for s in st["salons"] if s["id"] == st["appointments"][0]["salon_id"])
    ctx.say(ctx.pick(f"huỷ lịch hẹn ở {name}", f"mai bận rồi, huỷ lịch {name} đi"))
    ctx.call("salon_spa.my_appointments")
    ctx.call("salon_spa.cancel_appointment", appointment_id=st["appointments"][0]["id"])


# -- court_booking --------------------------------------------------------------------------------------------
COURTS = {"badminton": ([("Sân cầu lông Kỳ Hòa", "Kỳ Hòa"), ("Sân cầu lông Tiên Sơn", "Tiên Sơn"), ("Nhà thi đấu Trịnh Hoài Đức", "Trịnh Hoài Đức")],
                        ["sân cầu lông", "sân đánh cầu"]),
          "football": ([("Sân bóng Chảo Lửa", "Chảo Lửa"), ("Sân bóng Hoàng Mai", "Hoàng Mai"), ("Sân cỏ Thành Phát", "Thành Phát")],
                       ["sân bóng đá mini", "sân đá banh", "sân bóng"]),
          "tennis": ([("Sân tennis Lan Anh", "Lan Anh"), ("Sân tennis Hồ Tây", "Hồ Tây")], ["sân tennis", "sân quần vợt"]),
          "pickleball": ([("Sân pickleball Sky", "Sky"), ("Pickleball Thảo Điền", "Thảo Điền")], ["sân pickleball"])}
COURT_AREAS = ["Tân Bình", "Đống Đa", "Quận 10", "Sơn Trà", "Gò Vấp", "Thanh Xuân"]


def court_state(ctx: Ctx, sport=None, one=False, n_book=0):
    courts = []
    for sp, (names, _) in COURTS.items():
        k = 1 if (one and sp == sport) else ctx.rng.randint(1, len(names))
        for n, _ in ctx.rng.sample(names, k):
            courts.append({"name": n, "sport": sp, "area": ctx.rng.choice(COURT_AREAS), "price_per_hour": ctx.rng.choice([60000, 90000, 150000, 300000])})
    for i, c in zip(make_ids(ctx, ["ct", "san", "c"], len(courts)), courts):
        c["id"] = i
    slots = []
    for c in courts:
        for off in range(0, 4):
            for h in range(6, 22):
                slots.append({"court_id": c["id"], "start": iso(at(ctx, ctx.now + timedelta(days=off), h)), "booked": ctx.chance(0.35)})
    bookings = []
    for k in range(n_book):
        s = next(x for x in slots if not x["booked"] and x["start"] > iso(ctx.now + timedelta(days=1)))
        s["booked"] = True
        bookings.append({"id": f"crt_{k + 1:02d}", "court_id": s["court_id"], "start": s["start"], "hours": 1, "total": 90000, "status": "booked"})
    return {"courts": courts, "slots": slots, "bookings": bookings}


def _court_start(ctx: Ctx, st, court_id, hours):
    free = {s["start"] for s in st["slots"] if s["court_id"] == court_id and not s["booked"]}
    options = []
    for s in sorted(free):
        t = datetime.fromisoformat(s)
        if t <= ctx.now + timedelta(hours=1) or t.date() > (ctx.now + timedelta(days=2)).date() or t.hour < 6:
            continue
        if all(iso(t + timedelta(hours=h)) in free for h in range(hours)):
            options.append(t)
    if not options:
        raise Skip("no free slot")
    return ctx.rng.choice(options)


@template("court_booking", 1.4)
def court_book(ctx: Ctx):
    sport = ctx.rng.choice(list(COURTS))
    st = court_state(ctx, sport)
    ctx.install("court_booking", st)
    mine = [c for c in st["courts"] if c["sport"] == sport]
    c = ctx.rng.choice(mine)
    hours = ctx.rng.choice([1, 2, 2, 3])
    t = _court_start(ctx, st, c["id"], hours)
    named = len(mine) > 1
    short = next(sh for n, sh in COURTS[sport][0] if n == c["name"])
    noun = ctx.rng.choice(COURTS[sport][1])
    which = f"{noun} {short}" if named else noun
    ctx.say(ctx.pick(f"đặt {which} {say_int(hours, ctx.rng, 0.8)} tiếng từ {say_time(t.hour, 0, ctx.rng)} {say_day(ctx.now, t, ctx.rng)}",
                     f"{say_day(ctx.now, t, ctx.rng)} {say_time(t.hour, 0, ctx.rng)} anh em đi đánh, đặt {which} {say_int(hours, ctx.rng, 0.8)} tiếng"
                     if sport != "football" else f"{say_day(ctx.now, t, ctx.rng)} {say_time(t.hour, 0, ctx.rng)} đá bóng, đặt {which} {say_int(hours, ctx.rng, 0.8)} tiếng"))
    ctx.call("court_booking.find_courts", sport=sport, near=short if named else None)
    ctx.call("court_booking.free_slots", court_id=c["id"], date=_ymd(t))
    ctx.call("court_booking.book", court_id=c["id"], start=iso(t), hours=hours)


@template("court_booking", 0.5, "ask")
def court_book_ask(ctx: Ctx):
    sport = ctx.rng.choice(list(COURTS))
    ctx.install("court_booking", court_state(ctx, sport, one=True))
    hours = ctx.rng.choice([1, 2])
    ctx.say(ctx.pick(f"đặt {ctx.rng.choice(COURTS[sport][1])} {say_int(hours, ctx.rng, 0.8)} tiếng chiều mai",
                     f"mai đặt {ctx.rng.choice(COURTS[sport][1])} giúp {ctx.voice.me()}, chơi {say_int(hours, ctx.rng, 0.8)} tiếng"))
    ctx.call("court_booking.find_courts", sport=sport)
    ctx.ask("court_booking.book", "start")


@template("court_booking", 0.5)
def court_slots(ctx: Ctx):
    sport = ctx.rng.choice(list(COURTS))
    st = court_state(ctx, sport, one=True)
    ctx.install("court_booking", st)
    c = next(x for x in st["courts"] if x["sport"] == sport)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2]))
    ctx.say(ctx.pick(f"{say_day(ctx.now, day, ctx.rng)} {ctx.rng.choice(COURTS[sport][1])} còn trống giờ nào", f"xem giờ trống {ctx.rng.choice(COURTS[sport][1])} {say_day(ctx.now, day, ctx.rng)}"))
    ctx.call("court_booking.find_courts", sport=sport)
    ctx.call("court_booking.free_slots", court_id=c["id"], date=_ymd(day))


@template("court_booking", 0.4)
def court_cancel(ctx: Ctx):
    st = court_state(ctx, n_book=1)
    ctx.install("court_booking", st)
    c = next(x for x in st["courts"] if x["id"] == st["bookings"][0]["court_id"])
    ctx.say(ctx.pick(f"huỷ {c['name'].lower()} đã đặt", "trời mưa rồi, huỷ sân đã đặt đi"))
    ctx.call("court_booking.my_bookings")
    ctx.call("court_booking.cancel_booking", booking_id=st["bookings"][0]["id"])


# -- pharmacy -------------------------------------------------------------------------------------------------
DRUGS = [("Panadol Extra", "giảm đau hạ sốt", "hộp", 60000, "Panadol"), ("Efferalgan 500mg", "hạ sốt", "hộp", 45000, "Efferalgan"),
         ("Nước muối sinh lý 0.9%", "vệ sinh mũi", "chai", 8000, "nước muối"), ("Khẩu trang y tế 4 lớp", "khẩu trang", "hộp", 35000, "khẩu trang"),
         ("Vitamin C 1000mg", "vitamin", "lọ", 120000, "vitamin C"), ("Oresol 245", "bù nước điện giải", "gói", 3000, "Oresol"),
         ("Băng cá nhân Urgo", "băng dán vết thương", "hộp", 25000, "băng cá nhân"), ("Siro ho Prospan", "ho", "chai", 85000, "siro ho"),
         ("Nhiệt kế điện tử", "đo nhiệt độ", "cái", 90000, "nhiệt kế"), ("Men vi sinh Biogaia", "tiêu hoá", "hộp", 250000, "men vi sinh")]


def pharmacy_state(ctx: Ctx, n_orders=0):
    picks = ctx.rng.sample(DRUGS, ctx.rng.randint(6, 10))
    prods = [{"id": i, "name": n, "kind": k, "unit": u, "price": p, "stock": ctx.rng.choice([5, 20, 100])}
             for i, (n, k, u, p, _) in zip(make_ids(ctx, ["pr", "sp", "thuoc"], len(picks)), picks)]
    orders = [{"id": f"rx_{k + 1:02d}", "items": [{"product_id": prods[k]["id"], "quantity": 1}], "delivery": "standard",
               "total": prods[k]["price"] + 15000, "status": "placed"} for k in range(n_orders)]
    return {"products": prods, "orders": orders}, picks


@template("pharmacy", 1.3)
def pharmacy_order(ctx: Ctx):
    st, picks = pharmacy_state(ctx)
    ctx.install("pharmacy", st)
    n = ctx.rng.choice([1, 1, 2])
    ks = ctx.rng.sample(range(len(picks)), n)
    items, said = [], []
    for k in ks:
        qty = ctx.rng.choice([1, 1, 2, 3])
        items.append((k, qty))
        said.append(f"{say_int(qty, ctx.rng, 0.8)} {picks[k][2]} {picks[k][4]}")
    delivery, dsaid = ctx.rng.choice([("express", ctx.pick("giao nhanh", "giao gấp")), ("standard", ctx.pick("giao thường", "giao bình thường"))])
    ctx.say(ctx.pick(f"đặt mua {' với '.join(said)} ở nhà thuốc, {dsaid}", f"mua giúp {' và '.join(said)}, {dsaid} nhé"))
    for k, _ in items:
        ctx.call("pharmacy.search", query=picks[k][4])
    ctx.call("pharmacy.place_order", items=[{"product_id": st["products"][k]["id"], "quantity": q} for k, q in items], delivery=delivery)


@template("pharmacy", 0.5, "ask")
def pharmacy_order_ask(ctx: Ctx):
    st, picks = pharmacy_state(ctx)
    ctx.install("pharmacy", st)
    k = ctx.rng.randrange(len(picks))
    ctx.say(ctx.pick(f"đặt một {picks[k][2]} {picks[k][4]} ở nhà thuốc", f"mua {picks[k][4]} giao về nhà cho {ctx.voice.me()}"))
    ctx.call("pharmacy.search", query=picks[k][4])
    ctx.ask("pharmacy.place_order", "delivery")


@template("pharmacy", 0.5)
def pharmacy_search(ctx: Ctx):
    st, picks = pharmacy_state(ctx)
    ctx.install("pharmacy", st)
    kind = ctx.rng.choice(["hạ sốt", "ho", "tiêu hoá", "vitamin", "khẩu trang"])
    ctx.say(ctx.pick(f"nhà thuốc có thuốc {kind} nào", f"tìm đồ {kind} ở nhà thuốc online") if kind not in ("khẩu trang", "vitamin")
            else ctx.pick(f"nhà thuốc có {kind} không", f"tìm {kind} ở nhà thuốc"))
    ctx.call("pharmacy.search", query=kind)


@template("pharmacy", 0.4)
def pharmacy_cancel(ctx: Ctx):
    st, picks = pharmacy_state(ctx, n_orders=1)
    ctx.install("pharmacy", st)
    ctx.say(ctx.pick("huỷ đơn thuốc vừa đặt", f"mua được ở tiệm gần nhà rồi, huỷ đơn {picks[0][4]} đi"))
    ctx.call("pharmacy.my_orders")
    ctx.call("pharmacy.cancel_order", order_id=st["orders"][0]["id"])


# -- courier --------------------------------------------------------------------------------------------------
ADDRESSES = ["25 Trần Phú, Nha Trang", "12 Lê Lợi, Huế", "88 Nguyễn Văn Cừ, Ninh Kiều, Cần Thơ", "số 5 ngõ 120 Hoàng Quốc Việt, Hà Nội",
             "45 Hai Bà Trưng, Đà Lạt", "203 Điện Biên Phủ, Bình Thạnh", "17 Quang Trung, Vinh"]
WEIGHTS = [(0.5, "nửa ký"), (1, "một ký"), (1.5, "một ký rưỡi"), (2, "hai ký"), (3, "ba kí"), (5, "năm cân")]


def courier_state(ctx: Ctx, n=0):
    ships = [{"id": f"shp_{k + 1:02d}", "name": ctx.pick("Lan", "Tuấn", "Hoa"), "phone": "0912345678", "address": ctx.rng.choice(ADDRESSES),
              "weight_kg": 1, "service": "standard", "cod_amount": 0, "fee": 22000, "status": "awaiting_pickup"} for k in range(n)]
    return {"shipments": ships}


@template("courier", 1.2)
def courier_send_contact(ctx: Ctx):
    ctx.install("courier", courier_state(ctx))
    person, name = contact(ctx)
    if not person.get("phone"):
        raise Skip("no phone")
    addr = ctx.rng.choice(ADDRESSES)
    w, wsaid = ctx.rng.choice(WEIGHTS)
    cod = ctx.pick(None, None, 150000, 350000, 1200000)
    service, ssaid = ctx.rng.choice([(None, ""), (None, ""), ("express", ", gửi nhanh"), ("standard", ", gửi thường")])
    tail = f", thu hộ {say_money(cod, ctx.rng)}" if cod else ""
    ctx.say(f"tạo đơn gửi hàng cho {spoken_name(name)} ở {addr}, nặng {wsaid}{tail}{ssaid}")
    ctx.call("contacts.search", query=name)
    ctx.call("courier.create_shipment", receiver_name=person["name"], receiver_phone=person["phone"], address=addr, weight_kg=w, service=service,
             cod_amount=cod)


@template("courier", 0.6)
def courier_send_phone(ctx: Ctx):
    ctx.install("courier", courier_state(ctx))
    name = ctx.pick("chị Hoa", "anh Phúc", "cô Mai", "bạn Khánh")
    phone = "09" + "".join(str(ctx.rng.randint(0, 9)) for _ in range(8))
    addr = ctx.rng.choice(ADDRESSES)
    w, wsaid = ctx.rng.choice(WEIGHTS)
    ctx.say(f"gửi một đơn cho {name}, số điện thoại {phone}, địa chỉ {addr}, nặng {wsaid}")
    ctx.call("courier.create_shipment", receiver_name=name, receiver_phone=phone, address=addr, weight_kg=w)


@template("courier", 0.5)
def courier_quote(ctx: Ctx):
    ctx.install("courier", courier_state(ctx))
    w, wsaid = ctx.rng.choice(WEIGHTS)
    service, ssaid = ctx.rng.choice([(None, ""), ("express", " gửi nhanh"), ("standard", " gửi thường")])
    ctx.say(ctx.pick(f"gửi gói hàng {wsaid}{ssaid} hết bao nhiêu tiền", f"báo giá ship gói {wsaid}{ssaid}"))
    ctx.call("courier.get_quote", weight_kg=w, service=service)


@template("courier", 0.4)
def courier_cancel(ctx: Ctx):
    st = courier_state(ctx, n=1)
    ctx.install("courier", st)
    ctx.say(ctx.pick(f"huỷ đơn gửi cho {st['shipments'][0]['name']}", "khách không lấy nữa, huỷ đơn gửi hàng chưa lấy đi"))
    ctx.call("courier.list_shipments")
    ctx.call("courier.cancel_shipment", shipment_id=st["shipments"][0]["id"])


@template("courier", 0.4, "ask")
def courier_ask(ctx: Ctx):
    ctx.install("courier", courier_state(ctx))
    person, name = contact(ctx)
    if not person.get("phone"):
        raise Skip("no phone")
    addr = ctx.rng.choice(ADDRESSES)
    ctx.say(f"gửi hàng cho {spoken_name(name)} ở {addr}, thu hộ {say_money(ctx.rng.choice([200000, 450000]), ctx.rng)}")
    ctx.call("contacts.search", query=name)
    ctx.ask("courier.create_shipment", "weight_kg")


# -- marketplace ----------------------------------------------------------------------------------------------
ITEMS = {"electronics": [("iPhone 13 cũ 128GB", "iPhone 13", 8500000), ("Laptop Dell Latitude cũ", "laptop Dell", 6000000),
                         ("Tai nghe AirPods 2", "tai nghe AirPods", 1200000)],
         "home": [("Tủ lạnh Panasonic 2 cánh", "tủ lạnh", 3500000), ("Nồi chiên không dầu Lock&Lock", "nồi chiên không dầu", 900000),
                  ("Bàn làm việc gỗ", "bàn làm việc", 700000)],
         "vehicle": [("Xe đạp thể thao Giant", "xe đạp", 2500000), ("Xe máy Wave Alpha 2019", "Wave", 9000000), ("Xe đạp trẻ em", "xe đạp", 600000)],
         "baby": [("Xe đẩy em bé Joie", "xe đẩy em bé", 1500000), ("Ghế ăn dặm", "ghế ăn dặm", 400000)],
         "fashion": [("Áo khoác da nam", "áo khoác da", 600000), ("Giày Nike Air Force 1", "giày Nike", 1300000)]}
CAT_SAID = {"electronics": "đồ điện tử", "home": "đồ gia dụng", "vehicle": "xe cộ", "baby": "đồ mẹ và bé", "fashion": "thời trang"}
MY_ITEMS = [("Nồi cơm điện Sharp", "nồi cơm điện", "home", 350000), ("Quạt đứng Senko", "quạt đứng", "home", 250000), ("Xe đạp Asama", "xe đạp", "vehicle", 1200000),
            ("Điện thoại Samsung A52", "điện thoại Samsung", "electronics", 3000000), ("Váy bầu", "váy bầu", "fashion", 150000), ("Cũi em bé", "cũi em bé", "baby", 800000)]


def market_state(ctx: Ctx, query=None, mine=0):
    listings = []
    for cat, items in ITEMS.items():
        for title, q, price in items:
            for _ in range(ctx.rng.randint(1, 3) if q == query else ctx.rng.randint(0, 1)):
                listings.append({"title": title, "price": int(price * ctx.rng.uniform(0.7, 1.3) // 10000 * 10000), "category": cat,
                                 "area": ctx.rng.choice(SALON_AREAS), "seller": ctx.pick("Minh", "Thảo", "Hùng", "Ngọc"), "status": "selling", "mine": False})
    for title, _, cat, price in ctx.rng.sample(MY_ITEMS, mine):
        listings.append({"title": title, "price": price, "category": cat, "area": "", "seller": "tôi", "status": "selling", "mine": True})
    for i, x in zip(make_ids(ctx, ["ls", "tin", "ad"], len(listings)), listings):
        x["id"] = i
    return {"listings": listings, "saved": [], "messages": []}


def _spoken(q: str) -> str:
    return "xe Wave" if q == "Wave" else q


def _query_hits(st, q, max_price=None):
    from ..augment import fold
    return sorted((x for x in st["listings"] if not x["mine"] and fold(q) in fold(x["title"]) and (max_price is None or x["price"] <= max_price)),
                  key=lambda x: x["price"])


@template("marketplace", 0.8)
def market_search(ctx: Ctx):
    cat = ctx.rng.choice(list(ITEMS))
    _, q, price = ctx.rng.choice(ITEMS[cat])
    st = market_state(ctx, q)
    ctx.install("marketplace", st)
    cap = ctx.rng.choice([None, price, int(price * 1.2) // 100000 * 100000]) if price >= 500000 else None
    ctx.say(ctx.pick(f"tìm {_spoken(q)} cũ" + (f" dưới {say_money(cap, ctx.rng)}" if cap else ""), f"chợ đồ cũ có ai bán {_spoken(q)} không" + (f", tầm dưới {say_money(cap, ctx.rng)}" if cap else "")))
    ctx.call("marketplace.search", query=q, max_price=cap)


@template("marketplace", 0.8)
def market_message_cheapest(ctx: Ctx):
    cat = ctx.rng.choice(list(ITEMS))
    _, q, _ = ctx.rng.choice(ITEMS[cat])
    st = market_state(ctx, q)
    ctx.install("marketplace", st)
    hits = _query_hits(st, q)
    if len(hits) < 2 or hits[0]["price"] == hits[1]["price"]:
        raise Skip("need a unique cheapest")
    msg, said = ctx.rng.choice([("Món này còn không ạ?", "hỏi còn hàng không"), ("Bớt chút được không ạ?", "hỏi có bớt giá không"),
                                ("Cho mình xin địa chỉ xem hàng nhé", "xin địa chỉ để qua xem")])
    ctx.say(f"tìm {_spoken(q)} trên chợ đồ cũ, nhắn người bán cái rẻ nhất {said}")
    ctx.call("marketplace.search", query=q)
    ctx.call("marketplace.message_seller", listing_id=hits[0]["id"], content=msg)


@template("marketplace", 0.8)
def market_post(ctx: Ctx):
    ctx.install("marketplace", market_state(ctx))
    title, said, cat, _ = ctx.rng.choice(MY_ITEMS)
    price = ctx.rng.choice([150000, 300000, 500000, 800000, 1200000, 2500000])
    desc = ctx.pick(None, None, "còn mới 90%", "dùng được 1 năm", "bao test")
    ctx.say(ctx.pick(f"đăng bán cái {said} giá {say_money(price, ctx.rng)}, mục {CAT_SAID[cat]}" + (f", {desc}" if desc else ""),
                     f"đăng tin bán {said} cũ {say_money(price, ctx.rng)} vào mục {CAT_SAID[cat]}" + (f", ghi là {desc}" if desc else "")))
    ctx.call("marketplace.post_listing", title=said, price=price, category=cat, description=desc)


@template("marketplace", 0.5)
def market_sold(ctx: Ctx):
    st = market_state(ctx, mine=ctx.rng.choice([1, 2]))
    ctx.install("marketplace", st)
    x = ctx.rng.choice([x for x in st["listings"] if x["mine"]])
    said = next(s for t, s, _, _ in MY_ITEMS if t == x["title"])
    ctx.say(ctx.pick(f"cái {said} đăng bán bán được rồi, đánh dấu đã bán", f"đánh dấu tin {said} là đã bán"))
    ctx.call("marketplace.my_listings")
    ctx.call("marketplace.mark_sold", listing_id=x["id"])


@template("marketplace", 0.4)
def market_save(ctx: Ctx):
    cat = ctx.rng.choice(list(ITEMS))
    _, q, _ = ctx.rng.choice(ITEMS[cat])
    st = market_state(ctx, q)
    ctx.install("marketplace", st)
    hits = _query_hits(st, q)
    if not hits or (len(hits) > 1 and hits[0]["price"] == hits[1]["price"]):
        raise Skip("tie")
    ctx.say(ctx.pick(f"lưu tin {_spoken(q)} rẻ nhất lại để xem sau", f"tìm {_spoken(q)} rồi lưu cái rẻ nhất"))
    ctx.call("marketplace.search", query=q)
    ctx.call("marketplace.save_listing", listing_id=hits[0]["id"])


# -- insurance ------------------------------------------------------------------------------------------------
POLICY = {"health": ("Bảo hiểm sức khoẻ An Tâm", "bảo hiểm sức khoẻ", 4500000), "car": ("Bảo hiểm vật chất ô tô", "bảo hiểm ô tô", 8000000),
          "motorbike": ("Bảo hiểm bắt buộc xe máy", "bảo hiểm xe máy", 66000), "home": ("Bảo hiểm nhà Tư Gia", "bảo hiểm nhà", 1200000),
          "travel": ("Bảo hiểm du lịch quốc tế", "bảo hiểm du lịch", 600000)}


def insurance_state(ctx: Ctx, kinds=None, n_claims=0):
    kinds = kinds or ctx.rng.sample(list(POLICY), ctx.rng.randint(2, 4))
    pols = []
    for t in kinds:
        name, _, premium = POLICY[t]
        pols.append({"type": t, "name": name, "insured": ctx.profile.get("name") or "chủ hợp đồng",
                     "plate": _plate(ctx) if t in ("car", "motorbike") else None,
                     "expires": _ymd(ctx.now + timedelta(days=ctx.rng.randint(5, 300))), "premium": premium, "status": "active"})
    for i, p in zip(make_ids(ctx, ["pol", "hd", "bh"], len(pols)), pols):
        p["id"] = i
    claims = [{"id": f"clm_{k + 1:02d}", "policy_id": pols[0]["id"], "incident_date": _ymd(ctx.now - timedelta(days=10)), "amount": 2000000,
               "note": "khám bệnh", "status": ctx.pick("submitted", "approved", "need_documents")} for k in range(n_claims)]
    return {"policies": pols, "claims": claims}


def _plate(ctx: Ctx) -> str:
    return f"{ctx.rng.choice(['30', '29', '51', '59', '43'])}{ctx.rng.choice('ABEFGH')}-{ctx.rng.randint(100, 999)}.{ctx.rng.randint(10, 99)}"


@template("insurance", 0.7)
def insurance_expiry(ctx: Ctx):
    st = insurance_state(ctx)
    ctx.install("insurance", st)
    t = ctx.rng.choice(st["policies"])["type"]
    ctx.say(ctx.pick(f"{POLICY[t][1]} của {ctx.voice.me()} khi nào hết hạn", f"kiểm tra hạn {POLICY[t][1]}"))
    ctx.call("insurance.list_policies", type=t)


@template("insurance", 0.9)
def insurance_renew(ctx: Ctx):
    st = insurance_state(ctx)
    ctx.install("insurance", st)
    p = ctx.rng.choice(st["policies"])
    years = ctx.pick(None, 1, 2)
    ctx.say(ctx.pick(f"gia hạn {POLICY[p['type']][1]}" + (f" thêm {say_int(years, ctx.rng, 0.8)} năm" if years else ""),
                     f"{POLICY[p['type']][1]} sắp hết hạn, gia hạn" + (f" {say_int(years, ctx.rng, 0.8)} năm" if years else "") + " đi"))
    ctx.call("insurance.list_policies", type=p["type"])
    ctx.call("insurance.renew_policy", policy_id=p["id"], years=years)


@template("insurance", 0.8)
def insurance_claim(ctx: Ctx):
    kind = ctx.rng.choice(["car", "motorbike", "health"])
    st = insurance_state(ctx, kinds=[kind] + ctx.rng.sample([k for k in POLICY if k != kind], 1))
    ctx.install("insurance", st)
    p = next(x for x in st["policies"] if x["type"] == kind)
    what, amount = {"car": (ctx.pick("xe bị quẹt móp cửa", "xe bị vỡ đèn"), ctx.rng.choice([3500000, 5000000, 12000000])),
                    "motorbike": ("xe máy bị va chạm", ctx.rng.choice([800000, 1500000])),
                    "health": (ctx.pick("đi khám và chụp phim", "nằm viện hai ngày"), ctx.rng.choice([1800000, 6500000]))}[kind]
    days = ctx.rng.choice([1, 2, 3])
    day = ctx.now - timedelta(days=days)
    ctx.say(ctx.pick(f"{say_day(ctx.now, day, ctx.rng) if days == 1 else f'ngày {day.day} tháng {day.month}'} {what}, gửi yêu cầu bồi thường {POLICY[kind][1]} {say_money(amount, ctx.rng)}",
                     f"làm hồ sơ bồi thường {POLICY[kind][1]} {say_money(amount, ctx.rng)} cho vụ {what} ngày {day.day} tháng {day.month}"))
    ctx.call("insurance.list_policies", type=kind)
    ctx.call("insurance.file_claim", policy_id=p["id"], incident_date=_ymd(day), amount=amount, description=what)


@template("insurance", 0.4)
def insurance_claims(ctx: Ctx):
    ctx.install("insurance", insurance_state(ctx, n_claims=1))
    ctx.say(ctx.pick("yêu cầu bồi thường bảo hiểm của mình duyệt chưa", "xem tình trạng hồ sơ bồi thường"))
    ctx.call("insurance.list_claims")


@template("insurance", 0.4, "ask")
def insurance_claim_ask(ctx: Ctx):
    st = insurance_state(ctx, kinds=["health", "car"])
    ctx.install("insurance", st)
    ctx.say(ctx.pick("gửi yêu cầu bồi thường bảo hiểm sức khoẻ cho lần khám hôm qua", "làm bồi thường bảo hiểm sức khoẻ vụ đi khám hôm qua"))
    ctx.call("insurance.list_policies", type="health")
    ctx.ask("insurance.file_claim", "amount")
