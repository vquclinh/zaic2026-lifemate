"""Scenario templates for the invented apps (step C, lifemate/synth/invented): apps no organiser split has, so the
model learns to work from a schema it has never seen."""
from __future__ import annotations

from datetime import timedelta

from . import Ctx, Skip, template
from .common import at, make_ids, messenger
from .vi import iso, say_day, say_int, say_money, say_time

CITIES = ["Đà Lạt", "Nha Trang", "Đà Nẵng", "Hội An", "Phú Quốc", "Sa Pa", "Hạ Long", "Vũng Tàu", "Huế", "Quy Nhơn"]


def _day(ctx: Ctx, choices=(1, 2, 3, 5, 6, 8)):
    return ctx.now + timedelta(days=ctx.rng.choice(choices))


# -- hotel_booking --------------------------------------------------------------------------------------------
HOTEL_NAMES = ["Mường Thanh", "Vinpearl", "Ladalat", "Sunrise", "Hoàng Anh", "Mountain View", "Biển Xanh", "Liberty", "Saigon Morin",
               "Green Hill", "Đồi Thông", "Ocean Pearl"]


def hotel_state(ctx: Ctx, city: str, n_res=0):
    names = ctx.rng.sample(HOTEL_NAMES, ctx.rng.randint(3, 6))
    others = [c for c in CITIES if c != city]
    hotels = []
    for n in names:
        hotels.append({"name": f"Khách sạn {n} {city}", "city": city, "area": "trung tâm",
                       "price_per_night": ctx.rng.choice([450000, 650000, 900000, 1200000, 1800000, 2500000]),
                       "rating": round(ctx.rng.uniform(3.6, 4.9), 1), "rooms_left": ctx.rng.choice([1, 3, 6, 12])})
    other = ctx.rng.choice(others)
    hotels.append({"name": f"Khách sạn {ctx.rng.choice(HOTEL_NAMES)} {other}", "city": other, "area": "trung tâm",
                   "price_per_night": 700000, "rating": 4.2, "rooms_left": 5})
    for i, h in zip(make_ids(ctx, ["htl", "h", "hotel"], len(hotels)), hotels):
        h["id"] = i
    reservations = []
    for k in range(n_res):
        h = hotels[k]
        day = _day(ctx)
        reservations.append({"id": f"rsv_{k + 1:02d}", "hotel_id": h["id"], "check_in": day.strftime("%Y-%m-%d"), "nights": 2,
                             "rooms": 1, "total": h["price_per_night"] * 2, "status": "confirmed"})
    return {"hotels": hotels, "reservations": reservations}


@template("hotel_booking")
def hotel_search(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    ctx.install("hotel_booking", hotel_state(ctx, city))
    if ctx.chance(0.4):
        cap = ctx.rng.choice([700000, 1000000, 1500000])
        ctx.say(ctx.pick(f"tìm khách sạn ở {city} dưới {say_money(cap, ctx.rng)} một đêm", f"khách sạn {city} nào giá dưới {say_money(cap, ctx.rng)}"))
        ctx.call("hotel_booking.search_hotels", city=city, max_price=cap)
    else:
        ctx.say(ctx.pick(f"tìm khách sạn ở {city}", f"{city} có khách sạn nào còn phòng không", f"xem giúp khách sạn ở {city}"))
        ctx.call("hotel_booking.search_hotels", city=city)


@template("hotel_booking", 1.4)
def hotel_book(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    st = hotel_state(ctx, city)
    ctx.install("hotel_booking", st)
    local = [h for h in st["hotels"] if h["city"] == city]
    day = _day(ctx)
    nights = ctx.rng.choice([1, 2, 2, 3, 4])
    if ctx.chance(0.5):
        h = min(local, key=lambda x: x["price_per_night"])
        if sum(x["price_per_night"] == h["price_per_night"] for x in local) > 1:
            raise Skip("tie")
        which = "khách sạn rẻ nhất"
    else:
        h = ctx.rng.choice(local)
        which = "k" + h["name"].replace(f" {city}", "")[1:]
    ctx.say(ctx.pick(f"đặt {which} ở {city} {say_int(nights, ctx.rng, 0.8)} đêm từ {say_day(ctx.now, day, ctx.rng)}",
                     f"{say_day(ctx.now, day, ctx.rng)} {ctx.voice.me()} đi {city}, đặt phòng {which} {say_int(nights, ctx.rng, 0.8)} đêm"))
    ctx.call("hotel_booking.search_hotels", city=city)
    ctx.call("hotel_booking.book", hotel_id=h["id"], check_in=day.strftime("%Y-%m-%d"), nights=nights)


@template("hotel_booking", 0.6, "ask")
def hotel_book_ask(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    st = hotel_state(ctx, city)
    ctx.install("hotel_booking", st)
    h = ctx.rng.choice([x for x in st["hotels"] if x["city"] == city])
    which = "k" + h["name"].replace(f" {city}", "")[1:]
    day = _day(ctx)
    if ctx.chance(0.5):  # one missing value per request: train asks always name exactly one parameter
        ctx.say(ctx.pick(f"đặt {which} ở {city} từ {say_day(ctx.now, day, ctx.rng)}", f"{say_day(ctx.now, day, ctx.rng)} {ctx.voice.me()} đi {city}, đặt phòng {which}"))
        missing = "nights"
    else:
        nights = ctx.rng.choice([2, 3])
        ctx.say(ctx.pick(f"đặt {which} ở {city} {say_int(nights, ctx.rng, 0.8)} đêm", f"giữ cho {ctx.voice.me()} phòng {which} ở {city} {say_int(nights, ctx.rng, 0.8)} đêm"))
        missing = "check_in"
    ctx.call("hotel_booking.search_hotels", city=city)
    ctx.ask("hotel_booking.book", missing)


@template("hotel_booking", 0.7)
def hotel_cancel(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    st = hotel_state(ctx, city, n_res=1)
    ctx.install("hotel_booking", st)
    ctx.say(ctx.pick(f"huỷ phòng khách sạn ở {city} đã đặt", f"{ctx.voice.me()} không đi {city} nữa, huỷ đặt phòng đi"))
    ctx.call("hotel_booking.my_reservations")
    ctx.call("hotel_booking.cancel", reservation_id=st["reservations"][0]["id"])


# -- clinic_booking -------------------------------------------------------------------------------------------
SPECIALTIES = [("nhi", "khám cho con", "bác sĩ nhi"), ("răng hàm mặt", "khám răng", "nha sĩ"), ("da liễu", "khám da", "bác sĩ da liễu"),
               ("tim mạch", "khám tim", "bác sĩ tim mạch"), ("tai mũi họng", "khám tai mũi họng", "bác sĩ tai mũi họng"),
               ("mắt", "khám mắt", "bác sĩ mắt")]
DOCTORS = ["BS. Nguyễn Văn An", "BS. Trần Thị Hoa", "BS. Lê Minh Quân", "BS. Phạm Thu Hà", "BS. Đỗ Quang Huy", "BS. Vũ Thị Lan",
           "BS. Hoàng Đức Long", "BS. Bùi Ngọc Mai"]


def clinic_state(ctx: Ctx, n_apt=0):
    specs = ctx.rng.sample(SPECIALTIES, ctx.rng.randint(3, 5))
    names = ctx.rng.sample(DOCTORS, len(specs))
    ids = make_ids(ctx, ["doc", "bs", "dr"], len(specs))
    doctors = [{"id": i, "name": n, "specialty": s[0], "clinic": ctx.pick("Phòng khám Đa khoa Medlatec", "Bệnh viện Hồng Ngọc", "Phòng khám Vinmec")}
               for i, n, s in zip(ids, names, specs)]
    slots = []
    for d in doctors:
        for off in (1, 2, 3):
            day = ctx.now + timedelta(days=off)
            for h in ctx.rng.sample([8, 9, 10, 14, 15, 16], 3):
                slots.append({"doctor_id": d["id"], "start": iso(at(ctx, day, h)), "booked": ctx.chance(0.2)})
    appointments = []
    for k in range(n_apt):
        s = next(x for x in slots if not x["booked"])
        s["booked"] = True
        appointments.append({"id": f"apt_{k + 1:02d}", "doctor_id": s["doctor_id"], "start": s["start"], "status": "booked"})
    return {"doctors": doctors, "slots": slots, "appointments": appointments}, specs


@template("clinic_booking", 1.5)
def clinic_book(ctx: Ctx):
    st, specs = clinic_state(ctx)
    ctx.install("clinic_booking", st)
    k = ctx.rng.randrange(len(specs))
    spec, verb, _ = specs[k]
    doc = st["doctors"][k]
    free = [s for s in st["slots"] if s["doctor_id"] == doc["id"] and not s["booked"]]
    if not free:
        raise Skip("no slot")
    slot = ctx.rng.choice(free)
    start = __import__("datetime").datetime.fromisoformat(slot["start"])
    ctx.say(ctx.pick(f"đặt lịch {verb} lúc {say_time(start.hour, 0, ctx.rng)} {say_day(ctx.now, start, ctx.rng)}",
                     f"{say_day(ctx.now, start, ctx.rng)} {say_time(start.hour, 0, ctx.rng)} đặt khám chuyên khoa {spec}"))
    ctx.call("clinic_booking.find_doctors", specialty=spec)
    ctx.call("clinic_booking.available_slots", doctor_id=doc["id"], date=slot["start"][:10])
    ctx.call("clinic_booking.book", doctor_id=doc["id"], start=slot["start"])


@template("clinic_booking", 0.6)
def clinic_slots(ctx: Ctx):
    st, specs = clinic_state(ctx)
    ctx.install("clinic_booking", st)
    k = ctx.rng.randrange(len(specs))
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2]))
    ctx.say(ctx.pick(f"{say_day(ctx.now, day, ctx.rng)} {specs[k][2]} còn giờ trống nào", f"xem lịch trống khám {specs[k][0]} {say_day(ctx.now, day, ctx.rng)}"))
    ctx.call("clinic_booking.find_doctors", specialty=specs[k][0])
    ctx.call("clinic_booking.available_slots", doctor_id=st["doctors"][k]["id"], date=day.strftime("%Y-%m-%d"))


@template("clinic_booking", 0.6)
def clinic_cancel(ctx: Ctx):
    st, _ = clinic_state(ctx, n_apt=1)
    ctx.install("clinic_booking", st)
    ctx.say(ctx.pick("huỷ lịch khám đã đặt", f"{ctx.voice.me()} khỏe rồi, huỷ lịch hẹn bác sĩ đi"))
    ctx.call("clinic_booking.my_appointments")
    ctx.call("clinic_booking.cancel", appointment_id=st["appointments"][0]["id"])


@template("clinic_booking", 0.5, "ask")
def clinic_book_ask(ctx: Ctx):
    st, specs = clinic_state(ctx)
    ctx.install("clinic_booking", st)
    k = ctx.rng.randrange(len(specs))
    ctx.say(ctx.pick(f"đặt lịch {specs[k][1]}", f"đặt hẹn {specs[k][2]} giúp {ctx.voice.me()}"))
    ctx.call("clinic_booking.find_doctors", specialty=specs[k][0])
    ctx.ask("clinic_booking.book", "start")


# -- table_booking --------------------------------------------------------------------------------------------
RESTAURANTS = [("Lẩu Phan", "lẩu"), ("Nhà hàng Ngon", "món Việt"), ("Sushi Hokkaido", "Nhật"), ("Pizza 4P's", "Ý"), ("Gogi House", "nướng Hàn Quốc"),
               ("Quán Bụi", "món Việt"), ("Dimsum Tiến Phát", "Hoa"), ("Bò tơ Tây Ninh", "bò tơ"), ("Hải sản Biển Đông", "hải sản")]
AREAS = ["Hồ Tây", "Quận 1", "Cầu Giấy", "Thảo Điền", "Hoàn Kiếm", "Phú Mỹ Hưng"]


def table_state(ctx: Ctx, n_res=0):
    picks = ctx.rng.sample(RESTAURANTS, ctx.rng.randint(4, 7))
    ids = make_ids(ctx, ["res", "nh", "rst"], len(picks))
    rs = [{"id": i, "name": n, "cuisine": c, "area": ctx.rng.choice(AREAS), "address": f"{ctx.rng.randint(1, 200)} {ctx.rng.choice(AREAS)}"}
          for i, (n, c) in zip(ids, picks)]
    res = [{"id": f"tbl_{k + 1:02d}", "restaurant_id": rs[k]["id"], "time": iso(at(ctx, _day(ctx), 19)), "people": 4, "status": "confirmed"}
           for k in range(n_res)]
    return {"restaurants": rs, "reservations": res}


@template("table_booking", 1.5)
def table_reserve(ctx: Ctx):
    st = table_state(ctx)
    ctx.install("table_booking", st)
    r = ctx.rng.choice(st["restaurants"])
    people = ctx.rng.choice([2, 2, 4, 5, 6, 8, 10])
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1, 2, 5]))
    hour, minute = ctx.rng.choice([(11, 30), (12, 0), (18, 0), (18, 30), (19, 0), (19, 30)])
    start = at(ctx, day, hour, minute)
    if start <= ctx.now:
        raise Skip("past")
    note = ctx.pick(None, None, "phòng riêng", "bàn gần cửa sổ", "có ghế trẻ em")
    tail = f", lấy {note}" if note else ""
    ctx.say(ctx.pick(f"đặt bàn {say_int(people, ctx.rng, 0.8)} người ở {r['name']} lúc {say_time(hour, minute, ctx.rng)} {say_day(ctx.now, start, ctx.rng)}{tail}",
                     f"{say_day(ctx.now, start, ctx.rng)} {say_time(hour, minute, ctx.rng)} {ctx.voice.me()} đi ăn {r['name']}, đặt bàn {say_int(people, ctx.rng, 0.8)} người{tail}"))
    ctx.call("table_booking.search", query=r["name"])
    ctx.call("table_booking.reserve", restaurant_id=r["id"], time=iso(start), people=people, note=note)


@template("table_booking", 0.7)
def table_search(ctx: Ctx):
    st = table_state(ctx)
    ctx.install("table_booking", st)
    r = ctx.rng.choice(st["restaurants"])
    ctx.say(ctx.pick(f"tìm quán {r['cuisine']} ở {r['area']} để đặt bàn", f"khu {r['area']} có nhà hàng {r['cuisine']} nào"))
    ctx.call("table_booking.search", query=r["cuisine"], near=r["area"])


@template("table_booking", 0.6, "ask")
def table_reserve_ask(ctx: Ctx):
    st = table_state(ctx)
    ctx.install("table_booking", st)
    r = ctx.rng.choice(st["restaurants"])
    if ctx.chance(0.5):  # "tối nay" has no hour: the time is the one missing value
        people = ctx.rng.choice([2, 4, 6])
        ctx.say(ctx.pick(f"đặt bàn {say_int(people, ctx.rng, 0.8)} người ở {r['name']} tối nay", f"giữ một bàn {say_int(people, ctx.rng, 0.8)} người ở {r['name']} giúp {ctx.voice.me()}"))
        missing = "time"
    else:
        ctx.say(ctx.pick(f"đặt bàn ở {r['name']} lúc {say_time(19, 0, ctx.rng)} mai", f"mai bảy giờ tối giữ một bàn ở {r['name']}"))
        missing = "people"
    ctx.call("table_booking.search", query=r["name"])
    ctx.ask("table_booking.reserve", missing)


@template("table_booking", 0.6)
def table_cancel_and_tell(ctx: Ctx):
    st = table_state(ctx, n_res=1)
    ctx.install("table_booking", st)
    who, send, verb = messenger(ctx)
    name = next(r["name"] for r in st["restaurants"] if r["id"] == st["reservations"][0]["restaurant_id"])
    ctx.say(f"huỷ bàn ở {name} rồi {verb} {who} là hủy bữa tối nhé")
    ctx.call("table_booking.list_reservations")
    ctx.call("table_booking.cancel", reservation_id=st["reservations"][0]["id"])
    send("Huỷ bữa tối nhé")


# -- car_rental -----------------------------------------------------------------------------------------------
CARS = [("Toyota Vios", 5, 800000), ("Mitsubishi Xpander", 7, 1100000), ("VinFast VF8", 5, 1400000), ("Kia Carnival", 7, 1900000),
        ("Hyundai Accent", 5, 750000), ("Ford Everest", 7, 1600000), ("Mazda CX-5", 5, 1200000)]


def car_state(ctx: Ctx, city, n_rent=0):
    picks = ctx.rng.sample(CARS, ctx.rng.randint(3, 6))
    ids = make_ids(ctx, ["car", "xe", "v"], len(picks))
    cars = [{"id": i, "model": m, "seats": s, "city": city, "price_per_day": p, "available": True} for i, (m, s, p) in zip(ids, picks)]
    rentals = [{"id": f"rent_{k + 1:02d}", "car_id": cars[k]["id"], "from_date": _day(ctx).strftime("%Y-%m-%d"), "days": 2,
                "total": cars[k]["price_per_day"] * 2, "status": "booked"} for k in range(n_rent)]
    for k in range(n_rent):
        cars[k]["available"] = False
    return {"cars": cars, "rentals": rentals}


@template("car_rental", 1.3)
def car_book(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    st = car_state(ctx, city)
    ctx.install("car_rental", st)
    seven = ctx.chance(0.5)
    options = [c for c in st["cars"] if c["seats"] >= (7 if seven else 4)]
    if not options:
        raise Skip("no car")
    car = min(options, key=lambda c: c["price_per_day"])
    if sum(c["price_per_day"] == car["price_per_day"] for c in options) > 1:
        raise Skip("tie")
    day = _day(ctx)
    days = ctx.rng.choice([1, 2, 3, 4])
    seats_said = "xe bảy chỗ" if seven else "xe"
    ctx.say(ctx.pick(f"thuê {seats_said} tự lái rẻ nhất ở {city} {say_int(days, ctx.rng, 0.8)} ngày từ {say_day(ctx.now, day, ctx.rng)}",
                     f"{say_day(ctx.now, day, ctx.rng)} ra {city}, đặt thuê {seats_said} tự lái {say_int(days, ctx.rng, 0.8)} ngày, chọn chiếc rẻ nhất"))
    ctx.call("car_rental.search", city=city, seats=7 if seven else None)
    ctx.call("car_rental.book", car_id=car["id"], from_date=day.strftime("%Y-%m-%d"), days=days)


@template("car_rental", 0.6)
def car_search(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    ctx.install("car_rental", car_state(ctx, city))
    ctx.say(ctx.pick(f"ở {city} có xe tự lái nào cho thuê", f"tìm xe tự lái ở {city}"))
    ctx.call("car_rental.search", city=city)


@template("car_rental", 0.5)
def car_cancel(ctx: Ctx):
    city = ctx.rng.choice(CITIES)
    st = car_state(ctx, city, n_rent=1)
    ctx.install("car_rental", st)
    ctx.say(ctx.pick("huỷ xe tự lái đã thuê", f"không cần xe ở {city} nữa, huỷ thuê xe đi"))
    ctx.call("car_rental.my_rentals")
    ctx.call("car_rental.cancel", rental_id=st["rentals"][0]["id"])


# -- pet_care -------------------------------------------------------------------------------------------------
PETS = [("Mực", "chó", "Poodle"), ("Bông", "mèo", "Anh lông ngắn"), ("Vàng", "chó", "Corgi"), ("Mun", "mèo", "Mèo ta"), ("Lu", "chó", "Husky"),
        ("Kem", "mèo", "Ba Tư")]


def pet_state(ctx: Ctx):
    picks = ctx.rng.sample(PETS, ctx.rng.randint(1, 3))
    ids = make_ids(ctx, ["pet", "p"], len(picks))
    return {"pets": [{"id": i, "name": n, "species": s, "breed": b, "age": ctx.rng.randint(1, 9)} for i, (n, s, b) in zip(ids, picks)],
            "logs": [], "grooming": []}


@template("pet_care", 1.2)
def pet_log(ctx: Ctx):
    st = pet_state(ctx)
    ctx.install("pet_care", st)
    p = ctx.rng.choice(st["pets"])
    act, said = ctx.rng.choice([("feed", "cho ăn"), ("walk", "dắt đi dạo"), ("bath", "tắm"), ("medicine", "cho uống thuốc")])
    ctx.say(ctx.pick(f"ghi lại là đã {said} con {p['name']} rồi", f"vừa {said} bé {p['name']} xong, ghi nhật ký giúp", f"đánh dấu {p['name']} đã được {said}"))
    ctx.call("pet_care.list_pets")
    ctx.call("pet_care.log_activity", pet_id=p["id"], activity=act)


@template("pet_care", 1.0)
def pet_grooming(ctx: Ctx):
    st = pet_state(ctx)
    ctx.install("pet_care", st)
    p = ctx.rng.choice(st["pets"])
    service, said = ctx.rng.choice([("bath", "tắm"), ("haircut", "cắt tỉa lông"), ("full", "tắm và cắt tỉa trọn gói")])
    day = _day(ctx, (1, 2, 3))
    hour = ctx.rng.choice([9, 10, 14, 16])
    ctx.say(ctx.pick(f"đặt lịch {said} cho {p['name']} {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}",
                     f"{say_day(ctx.now, day, ctx.rng)} {say_time(hour, 0, ctx.rng)} đưa {p['name']} đi {said}, đặt lịch giúp"))
    ctx.call("pet_care.list_pets")
    ctx.call("pet_care.book_grooming", pet_id=p["id"], time=iso(at(ctx, day, hour)), service=service)


@template("pet_care", 0.4, "ask")
def pet_grooming_ask(ctx: Ctx):
    st = pet_state(ctx)
    ctx.install("pet_care", st)
    p = ctx.rng.choice(st["pets"])
    ctx.say(ctx.pick(f"đặt lịch tắm cho {p['name']}", f"hẹn tiệm tắm cho bé {p['name']} giúp {ctx.voice.me()}"))
    ctx.call("pet_care.list_pets")
    ctx.ask("pet_care.book_grooming", "time")


# -- laundry --------------------------------------------------------------------------------------------------
@template("laundry", 1.2)
def laundry_pickup(ctx: Ctx):
    ctx.install("laundry", {"orders": []})
    bags = ctx.rng.choice([1, 2, 2, 3])
    service, said = ctx.rng.choice([("wash_fold", "giặt sấy"), ("dry_clean", "giặt khô"), ("iron", "ủi đồ"), (None, "giặt đồ")])
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1, 1, 2]))
    hour = ctx.rng.choice([8, 9, 17, 18, 19])
    start = at(ctx, day, hour)
    if start <= ctx.now:
        start += timedelta(days=1)
    ctx.say(ctx.pick(f"hẹn bên giặt ủi qua lấy {say_int(bags, ctx.rng, 0.8)} túi đồ {said} lúc {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, start, ctx.rng)}",
                     f"{say_day(ctx.now, start, ctx.rng)} {say_time(hour, 0, ctx.rng)} cho người tới lấy {say_int(bags, ctx.rng, 0.8)} túi đồ đi {said}"))
    ctx.call("laundry.schedule_pickup", pickup_time=iso(start), bags=bags, service=service)


@template("laundry", 0.4, "ask")
def laundry_pickup_ask(ctx: Ctx):
    ctx.install("laundry", {"orders": []})
    if ctx.chance(0.5):  # one missing value per request: train asks always name exactly one parameter
        bags = ctx.rng.choice([1, 2, 3])
        ctx.say(ctx.pick(f"gọi bên giặt ủi tới lấy {say_int(bags, ctx.rng, 0.8)} túi đồ", f"đặt giặt ủi lấy tận nhà {say_int(bags, ctx.rng, 0.8)} túi đồ giúp tôi"))
        missing = "pickup_time"
    else:
        hour = ctx.rng.choice([8, 18])
        ctx.say(ctx.pick(f"hẹn giặt ủi tới lấy đồ lúc {say_time(hour, 0, ctx.rng)} mai", f"mai {say_time(hour, 0, ctx.rng)} gọi người tới lấy đồ giặt"))
        missing = "bags"
    ctx.ask("laundry.schedule_pickup", missing)


@template("laundry", 0.5)
def laundry_cancel(ctx: Ctx):
    t = at(ctx, ctx.now + timedelta(days=1), 9)
    ctx.install("laundry", {"orders": [{"id": "ldr_01", "pickup_time": iso(t), "bags": 2, "service": "wash_fold", "status": "scheduled"}]})
    ctx.say(ctx.pick("huỷ lịch lấy đồ giặt ngày mai", "khỏi giặt ủi nữa, huỷ đơn đi"))
    ctx.call("laundry.list_orders")
    ctx.call("laundry.cancel_order", order_id="ldr_01")


# -- traffic_fines --------------------------------------------------------------------------------------------
def fines_state(ctx: Ctx, one_fine=False):
    plates = [f"{ctx.rng.choice(['29A', '30G', '51F', '43A', '92B'])}-{ctx.rng.randint(100, 999)}.{ctx.rng.randint(10, 99)}" for _ in range(ctx.rng.randint(1, 2))]
    vehicles = [{"id": f"veh_{k + 1:02d}", "plate": p, "type": ctx.pick("car", "motorbike")} for k, p in enumerate(plates)]
    fines = []
    for p in plates:
        for _ in range((1 if p == plates[0] else 0) if one_fine else ctx.rng.randint(0, 2)):
            fines.append({"plate": p, "violation": ctx.pick("vượt đèn đỏ", "quá tốc độ", "đi sai làn", "đỗ sai quy định"),
                          "amount": ctx.rng.choice([800000, 1000000, 4000000, 6000000]), "date": (ctx.now - timedelta(days=ctx.rng.randint(3, 40))).strftime("%Y-%m-%d"),
                          "location": ctx.pick("ngã tư Kim Mã", "cầu Sài Gòn", "đường Nguyễn Văn Linh"), "status": "unpaid"})
    for i, f in zip(make_ids(ctx, ["fine", "pn"], len(fines)), fines):
        f["id"] = i
    return {"vehicles": vehicles, "fines": fines, "payments": []}


@template("traffic_fines", 1.0)
def fines_check(ctx: Ctx):
    st = fines_state(ctx)
    ctx.install("traffic_fines", st)
    v = ctx.rng.choice(st["vehicles"])
    if ctx.chance(0.5):
        ctx.say(ctx.pick(f"tra phạt nguội biển số {v['plate']}", f"xe {v['plate']} có bị phạt nguội không"))
        ctx.call("traffic_fines.check_fines", plate=v["plate"])
    else:
        if len(st["vehicles"]) > 1:
            raise Skip("several vehicles")
        ctx.say(ctx.pick("xe của tôi có bị phạt nguội không", "kiểm tra phạt nguội cho xe nhà mình"))
        ctx.call("traffic_fines.list_vehicles")
        ctx.call("traffic_fines.check_fines", plate=v["plate"])


@template("traffic_fines", 0.8)
def fines_pay(ctx: Ctx):
    st = fines_state(ctx, one_fine=True)
    ctx.install("traffic_fines", st)
    f = st["fines"][0]
    method, said = ctx.rng.choice([("ewallet", "bằng ví"), ("bank", "qua ngân hàng")])
    ctx.say(ctx.pick(f"tra phạt nguội xe {f['plate']}, có lỗi thì nộp luôn {said}", f"nộp phạt nguội cho xe {f['plate']} {said}"))
    ctx.call("traffic_fines.check_fines", plate=f["plate"])
    ctx.call("traffic_fines.pay_fine", fine_id=f["id"], method=method)


@template("traffic_fines", 0.3, "ask")
def fines_pay_ask(ctx: Ctx):
    st = fines_state(ctx, one_fine=True)
    ctx.install("traffic_fines", st)
    f = st["fines"][0]
    ctx.say(f"nộp phạt nguội cho xe {f['plate']}")
    ctx.call("traffic_fines.check_fines", plate=f["plate"])
    ctx.ask("traffic_fines.pay_fine", "method")


# -- air_quality ----------------------------------------------------------------------------------------------
AQ_PLACES = ["Hà Nội", "Cầu Giấy", "Hoàn Kiếm", "TP.HCM", "Quận 7", "Đà Nẵng", "Hải Phòng"]


def air_state(ctx: Ctx):
    readings, forecast = [], []
    for p in AQ_PLACES:
        aqi = ctx.rng.randint(30, 230)
        lvl = "tốt" if aqi < 50 else "trung bình" if aqi < 100 else "kém" if aqi < 150 else "xấu"
        readings.append({"location": p, "aqi": aqi, "level": lvl, "pm25": round(aqi * 0.45, 1), "updated": iso(ctx.now)})
        for off in (1, 2):
            forecast.append({"location": p, "date": (ctx.now + timedelta(days=off)).strftime("%Y-%m-%d"), "aqi": aqi + ctx.rng.randint(-30, 30), "level": lvl})
    return {"readings": readings, "forecast": forecast}


@template("air_quality", 1.0)
def air_now(ctx: Ctx):
    ctx.install("air_quality", air_state(ctx))
    p = ctx.rng.choice(AQ_PLACES)
    ctx.say(ctx.pick(f"không khí ở {p} hôm nay thế nào", f"chỉ số AQI ở {p} bao nhiêu", f"bụi mịn {p} giờ có cao không"))
    ctx.call("air_quality.get_aqi", location=p)


@template("air_quality", 0.6)
def air_forecast(ctx: Ctx):
    ctx.install("air_quality", air_state(ctx))
    p = ctx.rng.choice(AQ_PLACES)
    day = ctx.now + timedelta(days=1)
    ctx.say(ctx.pick(f"mai không khí ở {p} có ô nhiễm không", f"dự báo AQI {p} ngày mai"))
    ctx.call("air_quality.get_forecast", location=p, date=day.strftime("%Y-%m-%d"))


@template("air_quality", 0.6)
def air_then_close_windows(ctx: Ctx):
    ctx.require("reminders")
    st = air_state(ctx)
    ctx.install("air_quality", st)
    p = ctx.rng.choice(AQ_PLACES)
    reading = next(r for r in st["readings"] if r["location"] == p)
    t = at(ctx, ctx.now + timedelta(days=1), 7)
    ctx.say(f"xem AQI ở {p}, nếu trên 150 thì sáng mai 7 giờ nhắc {ctx.voice.me()} đeo khẩu trang")
    ctx.call("air_quality.get_aqi", location=p)
    if reading["aqi"] > 150:
        ctx.call("reminders.create", content="đeo khẩu trang", time=iso(t))


# -- sports ---------------------------------------------------------------------------------------------------
TEAMS = [("Việt Nam", "Thái Lan", "AFF Cup"), ("Hà Nội FC", "Công An Hà Nội", "V-League"), ("Thép Xanh Nam Định", "Hoàng Anh Gia Lai", "V-League"),
         ("Manchester United", "Liverpool", "Ngoại hạng Anh"), ("Real Madrid", "Barcelona", "La Liga"), ("Việt Nam", "Indonesia", "AFF Cup"),
         ("Arsenal", "Chelsea", "Ngoại hạng Anh")]


def sports_state(ctx: Ctx):
    picks = ctx.rng.sample(TEAMS, ctx.rng.randint(3, 5))
    ids = make_ids(ctx, ["m", "match", "trd"], len(picks))
    matches = []
    for i, (h, a, lg) in zip(ids, picks):
        day = ctx.now + timedelta(days=ctx.rng.choice([-1, 0, 1, 2, 3]))
        done = day.date() < ctx.now.date()
        matches.append({"id": i, "league": lg, "home": h, "away": a, "date": day.strftime("%Y-%m-%d"), "time": ctx.pick("19:30", "20:00", "02:00"),
                        "status": "finished" if done else "scheduled", "score": f"{ctx.rng.randint(0, 3)}-{ctx.rng.randint(0, 3)}" if done else None})
    return {"matches": matches, "followed": [], "alerts": []}


@template("sports", 1.0)
def sports_matches(ctx: Ctx):
    st = sports_state(ctx)
    ctx.install("sports", st)
    m = ctx.rng.choice(st["matches"])
    team = ctx.pick(m["home"], m["away"])
    ctx.say(ctx.pick(f"bao giờ {team} đá trận tiếp theo", f"lịch thi đấu của {team}", f"{team} đá với ai, mấy giờ"))
    ctx.call("sports.get_matches", team=team)


@template("sports", 0.6)
def sports_alert(ctx: Ctx):
    st = sports_state(ctx)
    ctx.install("sports", st)
    m = ctx.rng.choice([x for x in st["matches"] if x["status"] == "scheduled"] or [None])
    if m is None:
        raise Skip("no match")
    team = m["home"]
    if sum(team in (x["home"], x["away"]) for x in st["matches"]) > 1:
        raise Skip("team plays twice")
    ctx.say(ctx.pick(f"trận của {team} sắp tới thì báo {ctx.voice.me()} khi bắt đầu", f"bật thông báo trận {m['home']} gặp {m['away']}"))
    ctx.call("sports.get_matches", team=team)
    ctx.call("sports.set_match_alert", match_id=m["id"])


@template("sports", 0.4)
def sports_follow(ctx: Ctx):
    ctx.install("sports", sports_state(ctx))
    team = ctx.rng.choice(TEAMS)[ctx.rng.randint(0, 1)]
    ctx.say(ctx.pick(f"theo dõi đội {team}", f"thêm {team} vào đội yêu thích"))
    ctx.call("sports.follow_team", team=team)


# -- home_delivery --------------------------------------------------------------------------------------------
DELIVERY = [("Bình gas Petrolimex 12kg", "gas", 480000), ("Bình gas Saigon Petro 12kg", "gas", 465000), ("Nước Lavie bình 19L", "water", 65000),
            ("Nước Aquafina bình 19L", "water", 70000), ("Thùng nước suối 24 chai", "water", 95000)]


def delivery_state(ctx: Ctx):
    picks = ctx.rng.sample(DELIVERY, ctx.rng.randint(3, 5))
    ids = make_ids(ctx, ["dp", "sp", "prod"], len(picks))
    return {"products": [{"id": i, "name": n, "type": t, "price": p} for i, (n, t, p) in zip(ids, picks)], "orders": []}


@template("home_delivery", 1.0)
def delivery_order(ctx: Ctx):
    st = delivery_state(ctx)
    ctx.install("home_delivery", st)
    p = ctx.rng.choice(st["products"])
    brand = p["name"].split()[2] if p["type"] == "gas" else p["name"].split()[1]
    same = [x for x in st["products"] if brand in x["name"]]
    if len(same) != 1:
        raise Skip("ambiguous")
    qty = ctx.rng.choice([1, 1, 2, 3])
    unit = "bình" if p["type"] == "gas" or "bình" in p["name"] else "thùng"
    kind = "gas" if p["type"] == "gas" else "nước"
    ctx.say(ctx.pick(f"đặt {say_int(qty, ctx.rng, 0.9)} {unit} {kind} {brand} giao tới nhà", f"nhà hết {kind} rồi, gọi {say_int(qty, ctx.rng, 0.9)} {unit} {brand}"))
    ctx.call("home_delivery.list_products", type=p["type"])
    ctx.call("home_delivery.order", product_id=p["id"], quantity=qty)


@template("home_delivery", 0.5, "ask")
def delivery_ask(ctx: Ctx):
    st = delivery_state(ctx)
    gas = [p for p in st["products"] if p["type"] == "gas"]
    if len(gas) < 2:
        raise Skip("one gas")
    ctx.install("home_delivery", st)
    ctx.say(ctx.pick("hết gas rồi, đặt một bình gas", "gọi giao bình gas tới nhà"))
    ctx.call("home_delivery.list_products", type="gas")
    ctx.ask("home_delivery.order", "product_id")


# -- school_portal --------------------------------------------------------------------------------------------
KIDS = [("Bin", "3A"), ("Bông", "5B"), ("Na", "7A2"), ("Tí", "1C"), ("Sóc", "9A1")]
SUBJECTS = ["Toán", "Tiếng Việt", "Tiếng Anh", "Ngữ văn", "Khoa học"]


def school_state(ctx: Ctx):
    picks = ctx.rng.sample(KIDS, ctx.rng.randint(1, 2))
    ids = make_ids(ctx, ["hs", "kid", "st"], len(picks))
    children = [{"id": i, "name": n, "class": c, "school": "Trường Nguyễn Du"} for i, (n, c) in zip(ids, picks)]
    grades, tt = [], []
    for c in children:
        for s in SUBJECTS:
            grades.append({"child_id": c["id"], "subject": s, "score": ctx.rng.choice([6, 7, 7.5, 8, 8.5, 9, 10]),
                           "date": (ctx.now - timedelta(days=ctx.rng.randint(1, 20))).strftime("%Y-%m-%d")})
        for off in (0, 1):
            tt.append({"child_id": c["id"], "date": (ctx.now + timedelta(days=off)).strftime("%Y-%m-%d"), "periods": ctx.rng.sample(SUBJECTS, 4)})
    return {"children": children, "grades": grades, "timetable": tt, "messages": []}


@template("school_portal", 1.0)
def school_grades(ctx: Ctx):
    st = school_state(ctx)
    ctx.install("school_portal", st)
    c = ctx.rng.choice(st["children"])
    s = ctx.rng.choice(SUBJECTS)
    ctx.say(ctx.pick(f"xem điểm {s} của bé {c['name']}", f"{c['name']} được mấy điểm môn {s}"))
    ctx.call("school_portal.list_children")
    ctx.call("school_portal.get_grades", child_id=c["id"], subject=s)


@template("school_portal", 0.7)
def school_timetable(ctx: Ctx):
    st = school_state(ctx)
    ctx.install("school_portal", st)
    c = ctx.rng.choice(st["children"])
    day = ctx.now + timedelta(days=1)
    ctx.say(ctx.pick(f"mai {c['name']} học những môn gì", f"thời khoá biểu ngày mai của {c['name']}"))
    ctx.call("school_portal.list_children")
    ctx.call("school_portal.get_timetable", child_id=c["id"], date=day.strftime("%Y-%m-%d"))


@template("school_portal", 0.8)
def school_message(ctx: Ctx):
    st = school_state(ctx)
    ctx.install("school_portal", st)
    c = ctx.rng.choice(st["children"])
    content = ctx.pick(f"Hôm nay cháu {c['name']} bị ốm, xin cô cho cháu nghỉ học ạ", f"Chiều nay gia đình đón cháu {c['name']} sớm lúc 3 giờ ạ")
    reason = "xin cho cháu nghỉ học hôm nay vì bị ốm" if "ốm" in content else "chiều nay đón cháu sớm lúc 3 giờ"
    ctx.say(f"nhắn cô chủ nhiệm của {c['name']} là {reason}")
    ctx.call("school_portal.list_children")
    ctx.call("school_portal.message_teacher", child_id=c["id"], content=content)


# -- gym_classes ----------------------------------------------------------------------------------------------
CLASSES = [("Yoga buổi sáng", "yoga"), ("Zumba", "zumba"), ("Boxing cơ bản", "boxing"), ("Pilates", "pilates"), ("Spinning", "đạp xe"),
           ("Yoga phục hồi", "yoga")]


def gym_state(ctx: Ctx, n_book=0):
    classes = []
    for off in (0, 1, 2):
        day = ctx.now + timedelta(days=off)
        for name, kind in ctx.rng.sample(CLASSES, 3):
            hour = ctx.rng.choice([6, 7, 17, 18, 19])
            classes.append({"name": name, "type": kind, "start": iso(at(ctx, day, hour)), "trainer": ctx.pick("HLV Minh", "HLV Trang", "HLV Khoa"),
                            "spots": ctx.rng.choice([0, 2, 5, 10])})
    for i, c in zip(make_ids(ctx, ["cls", "gc", "lop"], len(classes)), classes):
        c["id"] = i
    bookings = [{"id": f"gbk_{k + 1:02d}", "class_id": classes[k + 3]["id"], "status": "booked"} for k in range(n_book)]
    return {"classes": classes, "bookings": bookings}


@template("gym_classes", 1.2)
def gym_book(ctx: Ctx):
    st = gym_state(ctx)
    ctx.install("gym_classes", st)
    day = ctx.now + timedelta(days=1)
    date = day.strftime("%Y-%m-%d")
    options = [c for c in st["classes"] if c["start"][:10] == date and c["spots"] > 0]
    if not options:
        raise Skip("no class")
    c = ctx.rng.choice(options)
    if sum(x["type"] == c["type"] for x in st["classes"] if x["start"][:10] == date) > 1:
        raise Skip("ambiguous type")
    hour = int(c["start"][11:13])
    ctx.say(ctx.pick(f"đặt chỗ lớp {c['type']} {say_time(hour, 0, ctx.rng)} mai ở phòng gym", f"mai {ctx.voice.me()} đi tập {c['type']}, giữ chỗ lớp đó"))
    ctx.call("gym_classes.list_classes", date=date, type=c["type"])
    ctx.call("gym_classes.book_class", class_id=c["id"])


@template("gym_classes", 0.6)
def gym_list(ctx: Ctx):
    ctx.install("gym_classes", gym_state(ctx))
    ctx.say(ctx.pick("hôm nay phòng gym có lớp gì", "xem lịch lớp tập hôm nay"))
    ctx.call("gym_classes.list_classes", date=ctx.now.strftime("%Y-%m-%d"))


@template("gym_classes", 0.5)
def gym_cancel(ctx: Ctx):
    st = gym_state(ctx, n_book=1)
    ctx.install("gym_classes", st)
    c = next(x for x in st["classes"] if x["id"] == st["bookings"][0]["class_id"])
    ctx.say(ctx.pick(f"huỷ chỗ lớp {c['type']} đã đặt", f"{ctx.voice.me()} bận rồi, huỷ lớp {c['name'].lower()}"))
    ctx.call("gym_classes.my_bookings")
    ctx.call("gym_classes.cancel_booking", booking_id=st["bookings"][0]["id"])


# -- combos with common apps ----------------------------------------------------------------------------------
@template("clinic_booking", 0.7)
def clinic_book_reminder(ctx: Ctx):
    ctx.require("reminders")
    st, specs = clinic_state(ctx)
    ctx.install("clinic_booking", st)
    k = ctx.rng.randrange(len(specs))
    doc = st["doctors"][k]
    free = [s for s in st["slots"] if s["doctor_id"] == doc["id"] and not s["booked"]]
    if not free:
        raise Skip("no slot")
    slot = ctx.rng.choice(free)
    from datetime import datetime
    start = datetime.fromisoformat(slot["start"])
    before = ctx.rng.choice([30, 60])
    said = "nửa tiếng" if before == 30 else "một tiếng"
    ctx.say(f"đặt lịch {specs[k][1]} {say_time(start.hour, 0, ctx.rng)} {say_day(ctx.now, start, ctx.rng)}, rồi nhắc {ctx.voice.me()} trước {said}")
    ctx.call("clinic_booking.find_doctors", specialty=specs[k][0])
    ctx.call("clinic_booking.available_slots", doctor_id=doc["id"], date=slot["start"][:10])
    ctx.call("clinic_booking.book", doctor_id=doc["id"], start=slot["start"])
    ctx.call("reminders.create", content=f"đi {specs[k][1]}", time=iso(start - timedelta(minutes=before)))


@template("hotel_booking", 0.6)
def hotel_book_reminder(ctx: Ctx):
    ctx.require("reminders")
    city = ctx.rng.choice(CITIES)
    st = hotel_state(ctx, city)
    ctx.install("hotel_booking", st)
    h = ctx.rng.choice([x for x in st["hotels"] if x["city"] == city])
    day = _day(ctx)
    nights = ctx.rng.choice([1, 2, 3])
    remind = at(ctx, day - timedelta(days=1), 20)
    if remind <= ctx.now:
        raise Skip("past")
    ctx.say(f"đặt {'k' + h['name'].replace(f' {city}', '')[1:]} ở {city} {say_int(nights, ctx.rng, 0.8)} đêm từ {say_day(ctx.now, day, ctx.rng)}, "
            f"rồi tám giờ tối hôm trước nhắc {ctx.voice.me()} soạn đồ")
    ctx.call("hotel_booking.search_hotels", city=city)
    ctx.call("hotel_booking.book", hotel_id=h["id"], check_in=day.strftime("%Y-%m-%d"), nights=nights)
    ctx.call("reminders.create", content="soạn đồ", time=iso(remind))


@template("table_booking", 0.7)
def table_reserve_and_tell(ctx: Ctx):
    st = table_state(ctx)
    ctx.install("table_booking", st)
    who, send, verb = messenger(ctx)
    r = ctx.rng.choice(st["restaurants"])
    people = ctx.rng.choice([2, 4, 6])
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2]))
    hour = ctx.rng.choice([18, 19])
    start = at(ctx, day, hour)
    when = f"{say_time(hour, 0, ctx.rng)} {say_day(ctx.now, start, ctx.rng)}"
    ctx.say(f"đặt bàn {say_int(people, ctx.rng, 0.8)} người ở {r['name']} {when}, xong {verb} {who} là tối đó đi ăn {r['name']}")
    ctx.call("table_booking.search", query=r["name"])
    ctx.call("table_booking.reserve", restaurant_id=r["id"], time=iso(start), people=people)
    send(f"Tối đó đi ăn {r['name']} nhé")


@template("gym_classes", 0.4)
def gym_book_alarm(ctx: Ctx):
    ctx.require("alarm")
    st = gym_state(ctx)
    ctx.install("gym_classes", st)
    date = (ctx.now + timedelta(days=1)).strftime("%Y-%m-%d")
    options = [c for c in st["classes"] if c["start"][:10] == date and c["spots"] > 0 and int(c["start"][11:13]) <= 7]
    if not options:
        raise Skip("no morning class")
    c = ctx.rng.choice(options)
    if sum(x["type"] == c["type"] for x in st["classes"] if x["start"][:10] == date) > 1:
        raise Skip("ambiguous type")
    hour = int(c["start"][11:13])
    ctx.say(f"đặt lớp {c['type']} sáng mai rồi đặt báo thức {say_time(hour - 1, 0, ctx.rng)}")
    ctx.call("gym_classes.list_classes", date=date, type=c["type"])
    ctx.call("gym_classes.book_class", class_id=c["id"])
    ctx.call("alarm.create", time=iso(at(ctx, ctx.now + timedelta(days=1), hour - 1)))
