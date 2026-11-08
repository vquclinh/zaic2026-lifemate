"""Scenario templates for the second batch of invented apps (step C): car, family and media at home
(connected_car, baby_tracker, photo_gallery, health_metrics, family_locator, vehicle_care, video_streaming, parental_control)."""
from __future__ import annotations

from datetime import timedelta

from . import Ctx, Skip, template
from .common import at, make_ids
from .vi import iso, say_day, say_int, say_money, say_time


def _ymd(d) -> str:
    return d.strftime("%Y-%m-%d")


def _plate(ctx: Ctx) -> str:
    return f"{ctx.rng.choice(['30', '29', '51', '59', '43'])}{ctx.rng.choice('ABEFGH')}-{ctx.rng.randint(100, 999)}.{ctx.rng.randint(10, 99)}"


# -- connected_car --------------------------------------------------------------------------------------------
CHARGERS = [("Trạm sạc Vincom Thảo Điền", "159 Xa lộ Hà Nội"), ("Trạm sạc Aeon Mall Long Biên", "27 Cổ Linh"), ("Trạm sạc Big C Thăng Long", "222 Trần Duy Hưng"),
            ("Trạm sạc Vinhomes Ocean Park", "Gia Lâm"), ("Trạm sạc Times City", "458 Minh Khai"), ("Trạm sạc Crescent Mall", "101 Tôn Dật Tiên")]


def car_state(ctx: Ctx, battery=None):
    battery = battery if battery is not None else ctx.rng.choice([15, 25, 40, 62, 80, 95])
    picks = ctx.rng.sample(CHARGERS, ctx.rng.randint(3, 5))
    dists = sorted(ctx.rng.sample([0.8, 1.5, 2.3, 3.1, 4.0, 6.5, 9.2], len(picks)))
    chargers = [{"id": i, "name": n, "address": a, "distance_km": d, "free_ports": ctx.rng.choice([0, 1, 2, 4]), "power_kw": ctx.rng.choice([30, 60, 150])}
                for i, (n, a), d in zip(make_ids(ctx, ["chg", "tram", "cs"], len(picks)), picks, dists)]
    car = {"name": ctx.pick("VinFast VF 8", "VinFast VF 5", "VinFast VF e34", "VinFast VF 6"), "plate": _plate(ctx), "battery_percent": battery,
           "range_km": battery * 4, "locked": ctx.chance(0.6), "climate": {"power": "off", "temperature": 24}, "charge_limit": 90, "charging": False}
    return {"car": car, "chargers": chargers, "reservations": []}


@template("connected_car", 1.0)
def car_lock(ctx: Ctx):
    st = car_state(ctx)
    ctx.install("connected_car", st)
    lock = not st["car"]["locked"]
    ctx.say(ctx.pick("khoá xe lại", "khoá cửa xe ô tô giùm", "quên khoá xe rồi, khoá lại đi") if lock else ctx.pick("mở khoá xe", "mở cửa xe cho mình", "mở khoá ô tô"))
    ctx.call("connected_car.set_lock", locked=lock)


@template("connected_car", 1.0)
def car_climate(ctx: Ctx):
    ctx.install("connected_car", car_state(ctx))
    if ctx.chance(0.75):
        t = ctx.rng.choice([18, 20, 22, 23, 24, 25, 26])
        with_t = ctx.chance(0.8)
        ctx.say(ctx.pick(f"bật điều hoà xe {t} độ" if with_t else "bật điều hoà xe trước đi", f"làm mát xe trước, để {t} độ" if with_t else "bật máy lạnh xe lên",
                         f"chuẩn bị ra xe, mở điều hoà {t} độ" if with_t else "mở điều hoà ô tô trước giùm"))
        ctx.call("connected_car.set_climate", power="on", temperature=t if with_t else None)
    else:
        ctx.say(ctx.pick("tắt điều hoà xe", "tắt máy lạnh trên xe"))
        ctx.call("connected_car.set_climate", power="off")


@template("connected_car", 0.6)
def car_status(ctx: Ctx):
    ctx.install("connected_car", car_state(ctx))
    ctx.say(ctx.pick("pin xe còn bao nhiêu phần trăm", "xe còn chạy được bao nhiêu cây số", "xe đã khoá chưa", "kiểm tra tình trạng xe điện"))
    ctx.call("connected_car.get_status")


@template("connected_car", 0.8)
def car_nearest_charger(ctx: Ctx):
    st = car_state(ctx)
    ctx.install("connected_car", st)
    free = [c for c in st["chargers"] if c["free_ports"] > 0]
    if not free:
        raise Skip("no free charger")
    c = min(free, key=lambda x: x["distance_km"])
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1]))
    hour = ctx.rng.choice([7, 12, 18, 19, 20, 21])
    t = at(ctx, day, hour)
    if t <= ctx.now:
        t += timedelta(days=1)
    ctx.say(ctx.pick(f"tìm trạm sạc gần nhất còn cổng trống rồi giữ chỗ lúc {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, t, ctx.rng)}",
                     f"{say_time(hour, 0, ctx.rng)} {say_day(ctx.now, t, ctx.rng)} {ctx.voice.me()} đi sạc, giữ cổng ở trạm gần nhất còn trống"))
    ctx.call("connected_car.find_chargers")
    ctx.call("connected_car.reserve_charger", charger_id=c["id"], time=iso(t))


@template("connected_car", 0.4)
def car_charge_limit(ctx: Ctx):
    ctx.install("connected_car", car_state(ctx))
    p = ctx.rng.choice([70, 80, 85, 100])
    ctx.say(ctx.pick(f"chỉ sạc pin xe tới {p} phần trăm thôi", f"đặt giới hạn sạc {p}%" if p < 100 else "cho sạc đầy pin xe một trăm phần trăm"))
    ctx.call("connected_car.set_charge_limit", percent=p)


@template("connected_car", 0.6)
def car_conditional_charger(ctx: Ctx):
    st = car_state(ctx)
    ctx.install("connected_car", st)
    th = ctx.rng.choice([20, 30, 50])
    ctx.say(f"xem pin xe, dưới {th} phần trăm thì tìm trạm sạc gần nhất")
    ctx.call("connected_car.get_status")
    if st["car"]["battery_percent"] < th:
        ctx.call("connected_car.find_chargers")


@template("connected_car", 0.4)
def car_climate_unlock(ctx: Ctx):
    st = car_state(ctx)
    if not st["car"]["locked"]:
        raise Skip("unlocked")
    ctx.install("connected_car", st)
    t = ctx.rng.choice([22, 24, 25])
    ctx.say(f"bật điều hoà xe {t} độ rồi mở khoá xe, {ctx.voice.me()} ra liền")
    ctx.call("connected_car.set_climate", power="on", temperature=t)
    ctx.call("connected_car.set_lock", locked=False)


# -- baby_tracker ---------------------------------------------------------------------------------------------
BABIES = ["Su", "Bơ", "Mít", "Gạo", "Bông", "Tôm"]


def baby_state(ctx: Ctx, n=None):
    names = ctx.rng.sample(BABIES, n or ctx.rng.choice([1, 1, 2]))
    babies = [{"id": i, "name": nm, "birth_date": _ymd(ctx.now - timedelta(days=ctx.rng.randint(40, 700)))}
              for i, nm in zip(make_ids(ctx, ["baby", "be", "b"], len(names)), names)]
    feedings = [{"id": f"fd_{k + 1:02d}", "baby_id": babies[0]["id"], "kind": "formula", "amount_ml": 90,
                 "time": iso((ctx.now - timedelta(hours=3 * (k + 1))).replace(microsecond=0))} for k in range(ctx.rng.randint(0, 3))]
    return {"babies": babies, "feedings": feedings, "sleeps": [], "diapers": []}


def _baby_ref(ctx: Ctx, st):
    b = ctx.rng.choice(st["babies"])
    named = len(st["babies"]) > 1 or ctx.chance(0.5)
    return b, (f"bé {b['name']}" if named else ctx.pick("bé", "con"))


@template("baby_tracker", 1.4)
def baby_feed(ctx: Ctx):
    st = baby_state(ctx)
    ctx.install("baby_tracker", st)
    b, who = _baby_ref(ctx, st)
    kind = ctx.rng.choice(["formula", "formula", "breast", "solid"])
    ml = ctx.rng.choice([60, 90, 100, 120, 150, 180]) if kind == "formula" else None
    when = None
    if ctx.chance(0.3):
        t = (ctx.now - timedelta(hours=ctx.rng.choice([1, 2]))).replace(minute=0, second=0, microsecond=0)
        if t.date() == ctx.now.date():
            when = t
    at_said = f" lúc {say_time(when.hour, 0, ctx.rng)}" if when else ""
    if kind == "formula":
        core = ctx.pick(f"{who}{at_said} bú {say_int(ml, ctx.rng)} ml sữa công thức, ghi lại", f"ghi {who} uống {ml} ml sữa bột{at_said}")
    elif kind == "breast":
        core = ctx.pick(f"{who} vừa bú mẹ xong, ghi cữ bú", f"ghi cữ bú mẹ cho {who}{at_said}")
    else:
        core = ctx.pick(f"{who} vừa ăn dặm xong, ghi lại", f"ghi {who} ăn dặm{at_said}")
    ctx.say(core)
    ctx.call("baby_tracker.list_babies")
    ctx.call("baby_tracker.log_feeding", baby_id=b["id"], kind=kind, amount_ml=ml, time=iso(when) if when else None)


@template("baby_tracker", 0.8)
def baby_sleep(ctx: Ctx):
    st = baby_state(ctx)
    ctx.install("baby_tracker", st)
    b, who = _baby_ref(ctx, st)
    end = ctx.now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=ctx.rng.choice([0, 1]))
    start = end - timedelta(hours=ctx.rng.choice([1, 2]), minutes=ctx.rng.choice([0, 30]))
    if start.date() != ctx.now.date():
        raise Skip("crosses midnight")
    ctx.say(ctx.pick(f"ghi {who} ngủ từ {say_time(start.hour, start.minute, ctx.rng)} tới {say_time(end.hour, end.minute, ctx.rng)}",
                     f"{who} ngủ một giấc từ {say_time(start.hour, start.minute, ctx.rng)} đến {say_time(end.hour, end.minute, ctx.rng)}, ghi nhật ký giùm"))
    ctx.call("baby_tracker.list_babies")
    ctx.call("baby_tracker.log_sleep", baby_id=b["id"], start=iso(start), end=iso(end))


@template("baby_tracker", 0.7)
def baby_diaper(ctx: Ctx):
    st = baby_state(ctx)
    ctx.install("baby_tracker", st)
    b, who = _baby_ref(ctx, st)
    kind, said = ctx.rng.choice([("wet", "tã ướt"), ("dirty", "tã bẩn"), ("both", "tã vừa ướt vừa bẩn")])
    ctx.say(ctx.pick(f"{who} vừa thay {said}, ghi lại", f"ghi lần thay tã cho {who}, {said}"))
    ctx.call("baby_tracker.list_babies")
    ctx.call("baby_tracker.log_diaper", baby_id=b["id"], kind=kind)


@template("baby_tracker", 0.6)
def baby_summary(ctx: Ctx):
    st = baby_state(ctx)
    ctx.install("baby_tracker", st)
    b, who = _baby_ref(ctx, st)
    ctx.say(ctx.pick(f"hôm nay {who} bú mấy cữ rồi", f"tổng hợp nhật ký hôm nay của {who}", f"hôm nay {who} uống được bao nhiêu sữa"))
    ctx.call("baby_tracker.list_babies")
    ctx.call("baby_tracker.day_summary", baby_id=b["id"], date=_ymd(ctx.now))


@template("baby_tracker", 0.5, "ask")
def baby_feed_ask(ctx: Ctx):
    st = baby_state(ctx, n=2)
    ctx.install("baby_tracker", st)
    ctx.say(ctx.pick(f"ghi là bé vừa bú {ctx.rng.choice([90, 120])} ml sữa công thức", "bé vừa bú mẹ xong, ghi lại"))
    ctx.call("baby_tracker.list_babies")
    ctx.ask("baby_tracker.log_feeding", "baby_id")


# -- photo_gallery --------------------------------------------------------------------------------------------
PLACES = ["Đà Lạt", "Vũng Tàu", "Hội An", "Sa Pa", "Hạ Long", "nhà ngoại", "Phú Quốc"]
PEOPLE = ["Bin", "Na", "mẹ", "bố", "ông bà"]
TAGS = ["sinh nhật", "biển", "đồ ăn", "hoàng hôn", "tốt nghiệp", "cắm trại"]
ALBUMS = ["Gia đình", "Du lịch", "Con yêu", "Bạn bè", "Kỷ niệm"]


def photo_state(ctx: Ctx, trip_place=None, trip_day=None, n_albums=None):
    photos = []
    for _ in range(ctx.rng.randint(10, 18)):
        day = ctx.now - timedelta(days=ctx.rng.randint(1, 70))
        place = ctx.rng.choice([p for p in PLACES if p != trip_place])
        photos.append({"taken": iso(at(ctx, day, ctx.rng.randint(7, 20))), "place": place, "people": ctx.rng.sample(PEOPLE, ctx.rng.randint(0, 2)),
                       "tags": ctx.rng.sample(TAGS, ctx.rng.randint(0, 1))})
    if trip_place:
        for _ in range(ctx.rng.randint(2, 5)):
            photos.append({"taken": iso(at(ctx, trip_day, ctx.rng.randint(7, 20))), "place": trip_place, "people": ctx.rng.sample(PEOPLE, ctx.rng.randint(0, 2)),
                           "tags": ctx.rng.sample(["biển", "hoàng hôn", "đồ ăn"], ctx.rng.randint(0, 1))})
    photos.sort(key=lambda p: p["taken"])
    for i, p in zip(make_ids(ctx, ["img", "ph", "anh"], len(photos)), photos):
        p["id"] = i
    albums = [{"id": f"alb_{k + 1:02d}", "name": n, "photo_ids": []} for k, n in enumerate(ctx.rng.sample(ALBUMS, n_albums or ctx.rng.randint(1, 3)))]
    return {"photos": photos, "albums": albums}


@template("photo_gallery", 0.8)
def photo_search(ctx: Ctx):
    st = photo_state(ctx)
    ctx.install("photo_gallery", st)
    if ctx.chance(0.5):
        place = ctx.rng.choice(PLACES)
        ctx.say(ctx.pick(f"tìm ảnh chụp ở {place}", f"mở mấy tấm hình ở {place} cho {ctx.voice.me()} xem"))
        ctx.call("photo_gallery.search_photos", query=place)
    else:
        first = (ctx.now.replace(day=1) - timedelta(days=1)).replace(day=1)
        last = ctx.now.replace(day=1) - timedelta(days=1)
        who = ctx.rng.choice(["Bin", "Na", "sinh nhật", "biển"])
        ctx.say(ctx.pick(f"tìm ảnh {who} chụp tháng trước", f"tháng trước có ảnh {who} nào không"))
        ctx.call("photo_gallery.search_photos", query=who, from_date=_ymd(first), to_date=_ymd(last))


@template("photo_gallery", 1.0)
def photo_album_from_trip(ctx: Ctx):
    place = ctx.rng.choice(PLACES)
    day = ctx.now - timedelta(days=ctx.rng.choice([1, 2, 5, 9]))
    st = photo_state(ctx, place, day)
    ctx.install("photo_gallery", st)
    ids = [p["id"] for p in st["photos"] if p["place"] == place and p["taken"][:10] == _ymd(day)]
    name = ctx.pick(f"{place} {day.day}/{day.month}", f"Đi {place}", "Chuyến đi chơi", f"Du lịch {place}")
    dsaid = say_day(ctx.now, day, ctx.rng) if (ctx.now.date() - day.date()).days <= 2 else f"ngày {day.day} tháng {day.month}"
    ctx.say(ctx.pick(f"gom ảnh chụp ở {place} {dsaid} vào album mới tên {name}", f"tạo album {name} với mấy tấm chụp ở {place} {dsaid}"))
    ctx.call("photo_gallery.search_photos", query=place, from_date=_ymd(day), to_date=_ymd(day))
    ctx.call("photo_gallery.create_album", name=name, photo_ids=ids)


@template("photo_gallery", 0.7)
def photo_add_to_album(ctx: Ctx):
    st = photo_state(ctx)
    ctx.install("photo_gallery", st)
    tag = ctx.rng.choice(TAGS)
    ids = [p["id"] for p in st["photos"] if tag in p["tags"]]
    if not ids:
        raise Skip("no photo with the tag")
    album = ctx.rng.choice(st["albums"])
    ctx.say(ctx.pick(f"thêm ảnh {tag} vào album {album['name']}", f"cho mấy tấm ảnh {tag} vô album {album['name']}"))
    ctx.call("photo_gallery.search_photos", query=tag)
    ctx.call("photo_gallery.list_albums")
    ctx.call("photo_gallery.add_to_album", album_id=album["id"], photo_ids=ids)


@template("photo_gallery", 0.3)
def photo_create_empty(ctx: Ctx):
    ctx.install("photo_gallery", photo_state(ctx))
    name = ctx.pick("Kỷ niệm 10 năm", "Ảnh thẻ", "Hoá đơn", "Công thức nấu ăn")
    ctx.say(ctx.pick(f"tạo album mới tên {name}", f"lập một album {name}"))
    ctx.call("photo_gallery.create_album", name=name)


# -- health_metrics -------------------------------------------------------------------------------------------
def metrics_state(ctx: Ctx):
    ms = []
    for k in range(ctx.rng.randint(3, 8)):
        t = ctx.now - timedelta(days=ctx.rng.randint(1, 20), hours=ctx.rng.randint(0, 5))
        ms.append({"type": "blood_pressure", "value": ctx.rng.randint(110, 145), "value2": ctx.rng.randint(70, 95), "unit": "mmHg",
                   "time": iso(t.replace(microsecond=0))})
    ms.sort(key=lambda m: m["time"])
    for i, m in zip(make_ids(ctx, ["msr", "m", "do"], len(ms)), ms):
        m["id"] = i
    return {"measurements": ms}


def _clock(ctx: Ctx):
    """None (just measured) or a clock time earlier today said by the user."""
    if ctx.chance(0.6):
        return None, ctx.pick("vừa đo ", "mới đo ", "")
    t = ctx.now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=ctx.rng.choice([1, 2, 3]))
    if t.date() != ctx.now.date():
        return None, "vừa đo "
    return t, f"lúc {say_time(t.hour, 0, ctx.rng)} đo "


@template("health_metrics", 1.0)
def metrics_bp(ctx: Ctx):
    ctx.install("health_metrics", metrics_state(ctx))
    sys_, dia = ctx.rng.randint(105, 160), ctx.rng.randint(65, 100)
    t, lead = _clock(ctx)
    ctx.say(ctx.pick(f"{lead}huyết áp {sys_} trên {dia}, ghi lại", f"ghi huyết áp {sys_} {dia}" + (f" lúc {say_time(t.hour, 0, ctx.rng)}" if t else ""),
                     f"{lead}được {sys_} trên {dia}, lưu vào chỉ số huyết áp"))
    ctx.call("health_metrics.log", type="blood_pressure", value=sys_, value2=dia, time=iso(t) if t else None)


@template("health_metrics", 0.7)
def metrics_weight(ctx: Ctx):
    ctx.install("health_metrics", metrics_state(ctx))
    kg = ctx.rng.choice([48, 52.5, 55, 58.3, 62.5, 65, 70.2, 74, 81.5])
    said = str(kg).replace(".", " phẩy ") if isinstance(kg, float) else str(kg)
    ctx.say(ctx.pick(f"cân nặng hôm nay {said} ký, ghi lại", f"ghi cân nặng {said} kg", f"mới lên cân được {said} cân, ghi lại"))
    ctx.call("health_metrics.log", type="weight", value=kg)


@template("health_metrics", 0.5)
def metrics_sugar(ctx: Ctx):
    ctx.install("health_metrics", metrics_state(ctx))
    v = ctx.rng.choice([5.2, 5.8, 6.1, 6.7, 7.4, 8.2])
    t, lead = _clock(ctx)
    ctx.say(f"{lead}đường huyết {str(v).replace('.', ' phẩy ')}, ghi giúp {ctx.voice.me()}")
    ctx.call("health_metrics.log", type="blood_sugar", value=v, time=iso(t) if t else None)


@template("health_metrics", 0.4)
def metrics_heart(ctx: Ctx):
    ctx.install("health_metrics", metrics_state(ctx))
    v = ctx.rng.randint(58, 105)
    ctx.say(ctx.pick(f"nhịp tim vừa đo {v}, ghi lại", f"ghi nhịp tim {v} nhịp một phút"))
    ctx.call("health_metrics.log", type="heart_rate", value=v)


@template("health_metrics", 0.6)
def metrics_fever_reminder(ctx: Ctx):
    ctx.require("reminders")
    ctx.install("health_metrics", metrics_state(ctx))
    v = ctx.rng.choice([37.8, 38.2, 38.5, 39.0, 39.4])
    later = ctx.rng.choice([30, 60])
    temp_said = f"{int(v)} độ {str(v).split('.')[1]}" if v % 1 else f"{int(v)} độ"
    ctx.say(f"bé sốt {temp_said}, ghi nhiệt độ lại rồi {'nửa tiếng' if later == 30 else 'một tiếng'} nữa nhắc {ctx.voice.me()} đo lại")
    ctx.call("health_metrics.log", type="temperature", value=v)
    ctx.call("reminders.create", content="đo lại nhiệt độ cho bé", time=iso((ctx.now + timedelta(minutes=later)).replace(microsecond=0)))


@template("health_metrics", 0.6)
def metrics_history(ctx: Ctx):
    ctx.install("health_metrics", metrics_state(ctx))
    days = ctx.rng.choice([7, 14, 30])
    ctx.say(ctx.pick(f"xem huyết áp {say_int(days, ctx.rng)} ngày qua", f"huyết áp của {ctx.voice.me()} {days} ngày gần đây thế nào"))
    ctx.call("health_metrics.history", type="blood_pressure", from_date=_ymd(ctx.now - timedelta(days=days)))


# -- family_locator -------------------------------------------------------------------------------------------
MEMBERS = [("Minh Anh", "con gái"), ("Bin", "con trai"), ("Hoa", "vợ"), ("Tuấn", "chồng"), ("bà nội", "mẹ"), ("Khang", "con trai út")]
SPOTS = ["trường Nguyễn Du", "nhà", "công ty", "nhà bà ngoại", "trung tâm tiếng Anh", "sân bóng"]


def locator_state(ctx: Ctx):
    picks = ctx.rng.sample(MEMBERS, ctx.rng.randint(2, 4))
    members = [{"id": i, "name": n, "relation": r, "place": ctx.rng.choice(SPOTS), "updated": iso((ctx.now - timedelta(minutes=ctx.rng.randint(1, 50))).replace(microsecond=0)),
                "battery": ctx.rng.randint(10, 100)} for i, (n, r) in zip(make_ids(ctx, ["mem", "tv", "fm"], len(picks)), picks)]
    return {"members": members, "alerts": [], "checkins": []}


def _member(ctx: Ctx, st):
    m = ctx.rng.choice(st["members"])
    if ctx.chance(0.4) and sum(x["relation"].split()[0] == m["relation"].split()[0] for x in st["members"]) == 1:
        return m, m["relation"].split()[0] if m["relation"] != "mẹ" else "bà nội"
    return m, (m["name"] if m["name"] != "bà nội" else "bà nội")


@template("family_locator", 1.0)
def locator_where(ctx: Ctx):
    st = locator_state(ctx)
    ctx.install("family_locator", st)
    m, who = _member(ctx, st)
    ctx.say(ctx.pick(f"{who} đang ở đâu", f"xem vị trí của {who}", f"{who} tới đâu rồi"))
    ctx.call("family_locator.list_members")
    ctx.call("family_locator.get_location", member_id=m["id"])


@template("family_locator", 1.0)
def locator_alert(ctx: Ctx):
    st = locator_state(ctx)
    ctx.install("family_locator", st)
    m, who = _member(ctx, st)
    place, event, said = ctx.rng.choice([("nhà", "arrive", f"khi {who} về tới nhà"), ("trường", "leave", f"khi {who} rời trường"),
                                         ("công ty", "leave", f"lúc {who} rời công ty"), ("nhà bà ngoại", "arrive", f"khi {who} tới nhà bà ngoại")])
    ctx.say(ctx.pick(f"báo {ctx.voice.me()} {said}", f"{said} thì báo cho {ctx.voice.me()}"))
    ctx.call("family_locator.list_members")
    ctx.call("family_locator.set_place_alert", member_id=m["id"], location=place, event=event)


@template("family_locator", 0.4)
def locator_checkin(ctx: Ctx):
    st = locator_state(ctx)
    ctx.install("family_locator", st)
    m, who = _member(ctx, st)
    ctx.say(ctx.pick(f"nhắc {who} báo vị trí", f"gửi yêu cầu cho {who} chia sẻ đang ở đâu"))
    ctx.call("family_locator.list_members")
    ctx.call("family_locator.request_checkin", member_id=m["id"])


# -- vehicle_care ---------------------------------------------------------------------------------------------
VEHICLES = [("Honda SH", "motorbike", "xe SH"), ("Honda Vision", "motorbike", "xe Vision"), ("Toyota Vios", "car", "xe Vios"),
            ("Yamaha Exciter", "motorbike", "xe Exciter"), ("Mazda 3", "car", "xe Mazda"), ("Honda Wave", "motorbike", "xe Wave")]
SERVICE_SAID = {"oil_change": "thay nhớt", "tyre": "thay lốp", "battery": "thay bình ắc quy", "maintenance": "bảo dưỡng", "wash": "rửa xe"}


def vehicle_state(ctx: Ctx, n=None):
    picks = ctx.rng.sample(VEHICLES, n or ctx.rng.randint(1, 3))
    vs = [{"id": i, "name": nm, "plate": _plate(ctx), "kind": k, "odometer_km": ctx.rng.randint(3000, 60000)}
          for i, (nm, k, _) in zip(make_ids(ctx, ["veh", "xe", "v"], len(picks)), picks)]
    services = []
    for v in vs:
        for _ in range(ctx.rng.randint(1, 3)):
            services.append({"vehicle_id": v["id"], "type": ctx.rng.choice(list(SERVICE_SAID)), "date": _ymd(ctx.now - timedelta(days=ctx.rng.randint(20, 300))),
                             "odometer_km": v["odometer_km"] - ctx.rng.randint(500, 3000), "cost": ctx.rng.choice([120000, 150000, 450000, 1200000])})
    for i, s in zip(make_ids(ctx, ["svc", "bd"], len(services)), services):
        s["id"] = i
    return {"vehicles": vs, "services": services, "appointments": []}, picks


@template("vehicle_care", 1.2)
def vehicle_log(ctx: Ctx):
    st, picks = vehicle_state(ctx)
    ctx.install("vehicle_care", st)
    k = ctx.rng.randrange(len(picks))
    v = st["vehicles"][k]
    typ = ctx.rng.choice(["oil_change", "oil_change", "tyre", "maintenance", "wash", "battery"])
    km = (v["odometer_km"] + ctx.rng.randint(50, 900)) // 10 * 10
    cost = {"oil_change": 150000, "tyre": 650000, "maintenance": 450000, "wash": 50000, "battery": 900000}[typ]
    yesterday = ctx.chance(0.25)
    when = "hôm qua" if yesterday else ctx.pick("hôm nay", "mới")
    ctx.say(ctx.pick(f"{when} {SERVICE_SAID[typ]} {picks[k][2]} ở {km} km, hết {say_money(cost, ctx.rng)}, ghi vào sổ bảo dưỡng",
                     f"ghi lại {when} {SERVICE_SAID[typ]} cho {picks[k][2]}, đồng hồ {km} cây, giá {say_money(cost, ctx.rng)}"))
    ctx.call("vehicle_care.list_vehicles")
    ctx.call("vehicle_care.log_service", vehicle_id=v["id"], type=typ, odometer_km=km, cost=cost,
             date=_ymd(ctx.now - timedelta(days=1)) if yesterday else None)


@template("vehicle_care", 0.7)
def vehicle_history(ctx: Ctx):
    st, picks = vehicle_state(ctx)
    ctx.install("vehicle_care", st)
    k = ctx.rng.randrange(len(picks))
    typ = ctx.rng.choice(["oil_change", "maintenance", "tyre"])
    ctx.say(ctx.pick(f"lần cuối {SERVICE_SAID[typ]} {picks[k][2]} là khi nào", f"xem lịch sử {SERVICE_SAID[typ]} của {picks[k][2]}"))
    ctx.call("vehicle_care.list_vehicles")
    ctx.call("vehicle_care.service_history", vehicle_id=st["vehicles"][k]["id"], type=typ)


@template("vehicle_care", 0.9)
def vehicle_book(ctx: Ctx):
    st, picks = vehicle_state(ctx)
    ctx.install("vehicle_care", st)
    k = ctx.rng.randrange(len(picks))
    typ = ctx.rng.choice(["maintenance", "maintenance", "oil_change", "wash", "tyre"])
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 5]))
    hour = ctx.rng.choice([8, 9, 10, 14, 16])
    ctx.say(ctx.pick(f"đặt lịch {SERVICE_SAID[typ]} {picks[k][2]} {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, day, ctx.rng)}",
                     f"{say_day(ctx.now, day, ctx.rng)} {say_time(hour, 0, ctx.rng)} mang {picks[k][2]} đi {SERVICE_SAID[typ]}, đặt lịch garage giúp"))
    ctx.call("vehicle_care.list_vehicles")
    ctx.call("vehicle_care.book_service", vehicle_id=st["vehicles"][k]["id"], type=typ, time=iso(at(ctx, day, hour)))


@template("vehicle_care", 0.4, "ask")
def vehicle_book_ask(ctx: Ctx):
    st, picks = vehicle_state(ctx)
    ctx.install("vehicle_care", st)
    k = ctx.rng.randrange(len(picks))
    typ = ctx.rng.choice(["maintenance", "wash", "oil_change"])
    ctx.say(ctx.pick(f"đặt lịch {SERVICE_SAID[typ]} {picks[k][2]} giúp {ctx.voice.me()}", f"hẹn garage {SERVICE_SAID[typ]} cho {picks[k][2]}"))
    ctx.call("vehicle_care.list_vehicles")
    ctx.ask("vehicle_care.book_service", "time")


# -- video_streaming ------------------------------------------------------------------------------------------
TITLES = [("Mai", "movie", "tâm lý Việt Nam", 1), ("Bố Già", "movie", "hài Việt Nam", 1), ("Hai Phượng", "movie", "hành động Việt Nam", 1),
          ("Avengers: Hồi kết", "movie", "siêu anh hùng Mỹ", 1), ("Your Name", "movie", "hoạt hình Nhật Bản", 1),
          ("Gia đình là số 1", "series", "sitcom Việt Nam", 80), ("Thương ngày nắng về", "series", "tâm lý Việt Nam", 70),
          ("Penthouse", "series", "tâm lý Hàn Quốc", 21), ("Squid Game", "series", "giật gân Hàn Quốc", 9), ("Hậu duệ mặt trời", "series", "tình cảm Hàn Quốc", 16)]


def video_state(ctx: Ctx, n_progress=0):
    picks = ctx.rng.sample(TITLES, ctx.rng.randint(6, 10))
    titles = [{"id": i, "title": t, "kind": k, "genre": g, "episodes": e if k == "series" else None}
              for i, (t, k, g, e) in zip(make_ids(ctx, ["vid", "ttl", "f"], len(picks)), picks)]
    series = [t for t in titles if t["kind"] == "series"]
    progress = [{"title_id": t["id"], "episode": ctx.rng.randint(1, t["episodes"] - 1), "minute": ctx.rng.randint(3, 40)}
                for t in ctx.rng.sample(series, min(n_progress, len(series)))]
    return {"titles": titles, "progress": progress, "watchlist": [], "now_playing": None}


@template("video_streaming", 1.0)
def video_play_movie(ctx: Ctx):
    st = video_state(ctx)
    ctx.install("video_streaming", st)
    movies = [t for t in st["titles"] if t["kind"] == "movie"]
    if not movies:
        raise Skip("no movie")
    t = ctx.rng.choice(movies)
    if sum(t["title"].lower() in x["title"].lower() for x in st["titles"]) > 1:
        raise Skip("title inside another")
    ctx.say(ctx.pick(f"mở phim {t['title']}", f"bật phim {t['title']} lên xem", f"cho {ctx.voice.me()} xem phim {t['title']}"))
    ctx.call("video_streaming.search", query=t["title"])
    ctx.call("video_streaming.play", title_id=t["id"])


@template("video_streaming", 1.0)
def video_play_episode(ctx: Ctx):
    st = video_state(ctx)
    ctx.install("video_streaming", st)
    series = [t for t in st["titles"] if t["kind"] == "series"]
    if not series:
        raise Skip("no series")
    t = ctx.rng.choice(series)
    ep = ctx.rng.randint(1, t["episodes"])
    ctx.say(ctx.pick(f"xem tập {say_int(ep, ctx.rng, 0.6)} phim {t['title']}", f"mở {t['title']} tập {ep}", f"bật tập {ep} {t['title']} cho {ctx.voice.me()}"))
    ctx.call("video_streaming.search", query=t["title"])
    ctx.call("video_streaming.play", title_id=t["id"], episode=ep)


@template("video_streaming", 0.8)
def video_continue(ctx: Ctx):
    n = ctx.rng.choice([1, 2])
    st = video_state(ctx, n_progress=n)
    if not st["progress"]:
        raise Skip("nothing in progress")
    ctx.install("video_streaming", st)
    p = ctx.rng.choice(st["progress"])
    title = next(t["title"] for t in st["titles"] if t["id"] == p["title_id"])
    if len(st["progress"]) == 1 and ctx.chance(0.6):
        ctx.say(ctx.pick("xem tiếp phim đang coi dở", "mở tiếp bộ phim hôm qua đang xem"))
    else:
        ctx.say(ctx.pick(f"xem tiếp {title}", f"mở tiếp {title} chỗ đang xem dở"))
    ctx.call("video_streaming.continue_watching")
    ctx.call("video_streaming.play", title_id=p["title_id"], episode=p["episode"])


@template("video_streaming", 0.5)
def video_watchlist(ctx: Ctx):
    st = video_state(ctx)
    ctx.install("video_streaming", st)
    t = ctx.rng.choice(st["titles"])
    if sum(t["title"].lower() in x["title"].lower() for x in st["titles"]) > 1:
        raise Skip("title inside another")
    ctx.say(ctx.pick(f"thêm phim {t['title']} vào danh sách xem sau", f"lưu {t['title']} để cuối tuần xem"))
    ctx.call("video_streaming.search", query=t["title"])
    ctx.call("video_streaming.add_to_watchlist", title_id=t["id"])


@template("video_streaming", 0.4)
def video_search_kind(ctx: Ctx):
    ctx.install("video_streaming", video_state(ctx))
    q, kind, said = ctx.rng.choice([("Hàn Quốc", "series", "phim bộ Hàn Quốc"), ("Việt Nam", "movie", "phim lẻ Việt Nam"), ("hoạt hình", None, "phim hoạt hình"),
                                    ("tâm lý", "series", "phim bộ tâm lý")])
    ctx.say(ctx.pick(f"có {said} nào hay không", f"tìm {said} cho {ctx.voice.me()}"))
    ctx.call("video_streaming.search", query=q, kind=kind)


# -- parental_control -----------------------------------------------------------------------------------------
KID_DEVICES = [("iPad của Bin", "Bin", "iPad"), ("Điện thoại của Na", "Na", "điện thoại"), ("Máy tính bảng của Tí", "Tí", "máy tính bảng"),
               ("Laptop của Sóc", "Sóc", "laptop")]
KID_APPS = ["TikTok", "YouTube", "Roblox", "Liên Quân Mobile", "Facebook"]


def parental_state(ctx: Ctx):
    picks = ctx.rng.sample(KID_DEVICES, ctx.rng.randint(1, 3))
    devices = [{"id": i, "name": n, "owner": o, "daily_limit_min": ctx.rng.choice([None, 120, 180]), "paused_minutes": None, "blocked_apps": []}
               for i, (n, o, _) in zip(make_ids(ctx, ["dev", "tb", "d"], len(picks)), picks)]
    usage = []
    for d in devices:
        for off in (0, 1):
            usage.append({"device_id": d["id"], "date": _ymd(ctx.now - timedelta(days=off)), "minutes": ctx.rng.randint(20, 300),
                          "top_apps": ctx.rng.sample(KID_APPS, 2)})
    return {"devices": devices, "usage": usage}, picks


def _kid(ctx: Ctx, picks, st):
    k = ctx.rng.randrange(len(picks))
    name, owner, kind = picks[k]
    said = ctx.pick(f"{kind} của {owner}", f"máy của {owner}", f"{kind} của bé {owner}")
    return st["devices"][k], owner, said


@template("parental_control", 0.8)
def parental_usage(ctx: Ctx):
    st, picks = parental_state(ctx)
    ctx.install("parental_control", st)
    d, owner, said = _kid(ctx, picks, st)
    ctx.say(ctx.pick(f"hôm nay {owner} dùng {said.split(' của ')[0]} bao lâu rồi", f"xem thời gian dùng {said} hôm nay"))
    ctx.call("parental_control.list_devices")
    ctx.call("parental_control.get_usage", device_id=d["id"], date=_ymd(ctx.now))


@template("parental_control", 0.8)
def parental_limit(ctx: Ctx):
    st, picks = parental_state(ctx)
    ctx.install("parental_control", st)
    d, owner, said = _kid(ctx, picks, st)
    minutes, msaid = ctx.rng.choice([(60, "một tiếng"), (90, "tiếng rưỡi"), (120, "hai tiếng"), (45, "45 phút")])
    ctx.say(ctx.pick(f"giới hạn {said} {msaid} mỗi ngày", f"mỗi ngày chỉ cho {owner} dùng máy {msaid} thôi"))
    ctx.call("parental_control.list_devices")
    ctx.call("parental_control.set_daily_limit", device_id=d["id"], minutes=minutes)


@template("parental_control", 0.8)
def parental_pause(ctx: Ctx):
    st, picks = parental_state(ctx)
    ctx.install("parental_control", st)
    d, owner, said = _kid(ctx, picks, st)
    minutes, msaid = ctx.rng.choice([(30, "nửa tiếng"), (60, "một tiếng"), (15, "mười lăm phút"), (120, "hai tiếng")])
    ctx.say(ctx.pick(f"tạm ngắt mạng {said} {msaid}", f"tới giờ ăn cơm rồi, khoá mạng {said} {msaid}"))
    ctx.call("parental_control.list_devices")
    ctx.call("parental_control.pause_internet", device_id=d["id"], minutes=minutes)


@template("parental_control", 0.6)
def parental_block(ctx: Ctx):
    st, picks = parental_state(ctx)
    ctx.install("parental_control", st)
    d, owner, said = _kid(ctx, picks, st)
    app = ctx.rng.choice(KID_APPS)
    ctx.say(ctx.pick(f"chặn {app} trên {said}", f"không cho {owner} chơi {app} nữa, chặn ứng dụng đó đi"))
    ctx.call("parental_control.list_devices")
    ctx.call("parental_control.block_app", device_id=d["id"], app_name=app)


@template("parental_control", 0.6)
def parental_conditional(ctx: Ctx):
    st, picks = parental_state(ctx)
    ctx.install("parental_control", st)
    d, owner, said = _kid(ctx, picks, st)
    th = ctx.rng.choice([120, 180])
    ctx.say(f"nếu hôm nay {owner} dùng máy quá {th // 60} tiếng thì ngắt mạng {said} một tiếng")
    ctx.call("parental_control.list_devices")
    ctx.call("parental_control.get_usage", device_id=d["id"], date=_ymd(ctx.now))
    used = next(u["minutes"] for u in st["usage"] if u["device_id"] == d["id"] and u["date"] == _ymd(ctx.now))
    if used > th:
        ctx.call("parental_control.pause_internet", device_id=d["id"], minutes=60)
