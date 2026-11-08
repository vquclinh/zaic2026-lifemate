"""Scenario templates for the second batch of invented apps (step C): phone, money and calendar utilities
(mobile_carrier, expense_tracker, toll_account, public_services, lunar_calendar, phone_settings, timer, power_outage)."""
from __future__ import annotations

from datetime import datetime, timedelta

from . import Ctx, Skip, template
from .common import at, make_ids
from .vi import iso, say_day, say_int, say_money, say_time
from ..invented._lunar import to_lunar, to_solar


def _ymd(d) -> str:
    return d.strftime("%Y-%m-%d")


# -- mobile_carrier -------------------------------------------------------------------------------------------
PACKAGES = [("D5", "Gói ngày 1GB", "data", 5000, 1, 1), ("D15", "Gói ngày 3GB", "data", 15000, 3, 1),
            ("ST90", "Data 1GB mỗi ngày, 30 ngày", "data", 90000, 30, 30), ("MAX120", "Data 60GB tháng", "data", 120000, 60, 30),
            ("BIG70", "Data 15GB tháng", "data", 70000, 15, 30), ("V50", "Gọi nội mạng 50 phút", "call", 50000, 0, 30),
            ("TK100", "Thoại 100 phút liên mạng", "call", 100000, 0, 30), ("SD135", "Combo 4GB mỗi ngày kèm gọi", "combo", 135000, 120, 30),
            ("V120", "Combo 2GB mỗi ngày, gọi nội mạng miễn phí", "combo", 120000, 60, 30)]


def carrier_state(ctx: Ctx, n_subs=0, balance=None):
    picks = ctx.rng.sample(PACKAGES, ctx.rng.randint(5, 9))
    ids = make_ids(ctx, ["pkg", "goi", "p"], len(picks))
    packages = [{"id": i, "code": c, "name": n, "type": t, "price": pr, "data_gb": gb, "days": d} for i, (c, n, t, pr, gb, d) in zip(ids, picks)]
    account = {"phone": "09" + "".join(str(ctx.rng.randint(0, 9)) for _ in range(8)),
               "main_balance": balance if balance is not None else ctx.rng.choice([8000, 25000, 60000, 150000, 300000]),
               "data_left_mb": ctx.rng.choice([120, 350, 800, 2500, 7000]), "minutes_left": ctx.rng.choice([0, 12, 45, 100])}
    subs = [{"id": f"sub_{k + 1:02d}", "package_id": packages[k]["id"], "code": packages[k]["code"], "status": "active", "auto_renew": True}
            for k in range(n_subs)]
    return {"account": account, "packages": packages, "subscriptions": subs}


def _say_code(ctx: Ctx, code: str) -> str:
    return ctx.pick(f"gói {code}", f"gói cước {code}", f"gói {code}", code)


@template("mobile_carrier", 1.0)
def carrier_account(ctx: Ctx):
    ctx.install("mobile_carrier", carrier_state(ctx))
    ctx.say(ctx.pick("tài khoản điện thoại còn bao nhiêu tiền", "kiểm tra xem sim còn bao nhiêu data", "điện thoại mình còn mấy gigabyte 4G vậy",
                     "xem tài khoản chính còn bao nhiêu", "còn bao nhiêu phút gọi với data", "tra cứu tài khoản thuê bao"))
    ctx.call("mobile_carrier.get_account")


@template("mobile_carrier", 1.2)
def carrier_register_code(ctx: Ctx):
    st = carrier_state(ctx, balance=ctx.rng.choice([150000, 200000, 300000]))
    ctx.install("mobile_carrier", st)
    p = ctx.rng.choice(st["packages"])
    lead = ctx.pick("", "", "tháng này xài nhiều mạng quá, ", "sắp đi công tác, ", "hết data rồi, ")
    ctx.say(lead + ctx.pick(f"đăng ký {_say_code(ctx, p['code'])}", f"đăng ký {_say_code(ctx, p['code'])} cho {ctx.voice.me()}",
                            f"đăng ký giúp {_say_code(ctx, p['code'])} của nhà mạng"))
    ctx.call("mobile_carrier.list_packages")
    ctx.call("mobile_carrier.register_package", package_id=p["id"])


@template("mobile_carrier", 0.8)
def carrier_register_cheapest(ctx: Ctx):
    st = carrier_state(ctx, balance=300000)
    ctx.install("mobile_carrier", st)
    daily = ctx.chance(0.4)
    options = [p for p in st["packages"] if p["type"] == "data" and (p["days"] == 1) == daily]
    if not options:
        raise Skip("no data package")
    p = min(options, key=lambda x: x["price"])
    if sum(x["price"] == p["price"] for x in options) > 1:
        raise Skip("tie")
    kind = ctx.pick("gói data ngày", "gói data theo ngày") if daily else ctx.pick("gói data tháng", "gói data 30 ngày")
    ctx.say(ctx.pick(f"đăng ký {kind} rẻ nhất", f"đăng ký cho {ctx.voice.me()} {kind} nào rẻ nhất", f"tìm {kind} rẻ nhất rồi đăng ký luôn"))
    ctx.call("mobile_carrier.list_packages", type="data")
    ctx.call("mobile_carrier.register_package", package_id=p["id"])


@template("mobile_carrier", 0.5, "ask")
def carrier_register_ask(ctx: Ctx):
    st = carrier_state(ctx, balance=300000)
    if sum(p["type"] == "data" for p in st["packages"]) < 2:
        raise Skip("one data package")
    ctx.install("mobile_carrier", st)
    ctx.say(ctx.pick(f"đăng ký gói data cho {ctx.voice.me()}", "đăng ký thêm data đi", "mua thêm gói 4G giúp mình"))
    ctx.call("mobile_carrier.list_packages", type="data")
    ctx.ask("mobile_carrier.register_package", "package_id")


@template("mobile_carrier", 0.6)
def carrier_cancel(ctx: Ctx):
    st = carrier_state(ctx, n_subs=ctx.rng.choice([1, 2]))
    ctx.install("mobile_carrier", st)
    sub = ctx.rng.choice(st["subscriptions"])
    ctx.say(ctx.pick(f"huỷ {_say_code(ctx, sub['code'])} đang dùng", f"không xài {_say_code(ctx, sub['code'])} nữa, huỷ đi",
                     f"huỷ gia hạn {_say_code(ctx, sub['code'])}"))
    ctx.call("mobile_carrier.get_account")
    ctx.call("mobile_carrier.cancel_package", subscription_id=sub["id"])


@template("mobile_carrier", 0.6)
def carrier_low_data(ctx: Ctx):
    st = carrier_state(ctx, balance=200000)
    day = [p for p in st["packages"] if p["type"] == "data" and p["days"] == 1]
    if not day:
        raise Skip("no daily package")
    p = ctx.rng.choice(day)
    ctx.install("mobile_carrier", st)
    ctx.say(f"xem còn bao nhiêu data, nếu dưới 1 GB thì đăng ký thêm {_say_code(ctx, p['code'])}")
    ctx.call("mobile_carrier.get_account")
    if st["account"]["data_left_mb"] < 1024:
        ctx.call("mobile_carrier.list_packages")
        ctx.call("mobile_carrier.register_package", package_id=p["id"])


# -- expense_tracker ------------------------------------------------------------------------------------------
SPENDING = {"food": [("ăn sáng", 35000, 60000), ("cà phê", 25000, 55000), ("trà sữa", 30000, 65000), ("đi chợ", 150000, 450000),
                     ("ăn trưa với đồng nghiệp", 60000, 150000), ("bún bò", 40000, 60000)],
            "transport": [("đổ xăng", 60000, 120000), ("đi Grab", 35000, 120000), ("gửi xe", 5000, 30000), ("taxi ra sân bay", 180000, 350000)],
            "shopping": [("mua áo", 150000, 600000), ("mua giày", 300000, 1200000), ("đồ Shopee", 80000, 400000)],
            "bills": [("tiền điện", 400000, 1600000), ("tiền nước", 80000, 250000), ("tiền mạng", 165000, 300000), ("tiền nhà", 3000000, 6000000)],
            "health": [("mua thuốc", 50000, 300000), ("khám răng", 200000, 800000)],
            "education": [("học phí tiếng Anh cho con", 1500000, 4000000), ("mua sách", 80000, 300000)],
            "entertainment": [("xem phim", 90000, 250000), ("hát karaoke", 300000, 800000)],
            "family": [("đi đám cưới", 500000, 2000000), ("biếu ông bà", 1000000, 3000000), ("mua quà sinh nhật mẹ", 300000, 1000000)]}
CATEGORY_SAID = {"food": "ăn uống", "transport": "đi lại", "shopping": "mua sắm", "bills": "hoá đơn", "health": "thuốc men",
                 "education": "học hành", "entertainment": "giải trí", "family": "hiếu hỉ"}


def _amount(ctx: Ctx, lo, hi):
    step = 1000 if hi < 200000 else 10000 if hi < 2000000 else 100000
    return ctx.rng.randrange(lo // step, hi // step + 1) * step


def expense_state(ctx: Ctx, n=4):
    entries = []
    for k in range(n):
        cat = ctx.rng.choice(list(SPENDING))
        item, lo, hi = ctx.rng.choice(SPENDING[cat])
        day = ctx.now - timedelta(days=ctx.rng.randint(0, 12))
        entries.append({"type": "expense", "amount": _amount(ctx, lo, hi), "category": cat, "note": item, "date": _ymd(day)})
    entries.sort(key=lambda e: e["date"])
    for i, e in zip(make_ids(ctx, ["exp", "e", "ct"], len(entries)), entries):
        e["id"] = i
    return {"entries": entries, "budgets": []}


@template("expense_tracker", 2.0)
def expense_add(ctx: Ctx):
    ctx.install("expense_tracker", expense_state(ctx))
    cat = ctx.rng.choice(list(SPENDING))
    item, lo, hi = ctx.rng.choice(SPENDING[cat])
    amount = _amount(ctx, lo, hi)
    money = say_money(amount, ctx.rng)
    yesterday = ctx.chance(0.25)
    when = ctx.pick("hôm qua ", "bữa qua ") if yesterday else ""
    ctx.say(ctx.pick(f"ghi chi {money} {item} {when}".strip(), f"{when}vừa {item} hết {money}, ghi vào sổ chi tiêu",
                     f"{when}{item} {money}, ghi lại {ctx.voice.please()}".strip(), f"thêm khoản chi {item} {money} {when}vào sổ thu chi"))
    ctx.call("expense_tracker.add_entry", type="expense", amount=amount, category=cat, note=item,
             date=_ymd(ctx.now - timedelta(days=1)) if yesterday else None)


@template("expense_tracker", 0.6)
def expense_income(ctx: Ctx):
    ctx.install("expense_tracker", expense_state(ctx))
    item, cat, amount = ctx.rng.choice([("lương tháng", "salary", ctx.rng.choice([9000000, 12000000, 15000000, 22000000])),
                                        ("thưởng dự án", "salary", ctx.rng.choice([2000000, 5000000])),
                                        ("bán đồ cũ", "other", ctx.rng.choice([300000, 800000, 1500000]))])
    ctx.say(ctx.pick(f"ghi khoản thu {item} {say_money(amount, ctx.rng)}", f"mới nhận {item} {say_money(amount, ctx.rng)}, ghi vào sổ thu"))
    ctx.call("expense_tracker.add_entry", type="income", amount=amount, category=cat, note=item)


@template("expense_tracker", 0.8)
def expense_summary(ctx: Ctx):
    ctx.install("expense_tracker", expense_state(ctx))
    if ctx.chance(0.6):
        ctx.say(ctx.pick("tháng này tiêu hết bao nhiêu tiền rồi", "xem tổng chi tiêu tháng này", "tháng này thu chi thế nào"))
        ctx.call("expense_tracker.get_summary")
    else:
        prev = ctx.now.replace(day=1) - timedelta(days=1)
        ctx.say(ctx.pick("tháng trước tiêu hết bao nhiêu", f"tổng kết chi tiêu tháng {prev.month} cho {ctx.voice.me()}"))
        ctx.call("expense_tracker.get_summary", month=prev.strftime("%Y-%m"))


@template("expense_tracker", 0.6)
def expense_list(ctx: Ctx):
    st = expense_state(ctx, n=6)
    ctx.install("expense_tracker", st)
    if ctx.chance(0.5):
        y = _ymd(ctx.now - timedelta(days=1))
        ctx.say(ctx.pick("hôm qua mình chi những khoản gì", "liệt kê các khoản chi hôm qua"))
        ctx.call("expense_tracker.list_entries", from_date=y, to_date=y)
    else:
        cat = ctx.rng.choice(list(CATEGORY_SAID))
        if ctx.now.day == 1:
            raise Skip("first of month")
        ctx.say(ctx.pick(f"xem các khoản {CATEGORY_SAID[cat]} từ đầu tháng tới giờ", f"từ đầu tháng tới nay chi những gì cho {CATEGORY_SAID[cat]}"))
        ctx.call("expense_tracker.list_entries", from_date=_ymd(ctx.now.replace(day=1)), to_date=_ymd(ctx.now), category=cat)


@template("expense_tracker", 0.6)
def expense_budget(ctx: Ctx):
    ctx.install("expense_tracker", expense_state(ctx))
    cat = ctx.rng.choice(["food", "transport", "shopping", "entertainment", "bills"])
    amount = ctx.rng.choice([1000000, 1500000, 2000000, 3000000, 4000000, 5000000])
    nxt = ctx.chance(0.3)
    month = (ctx.now.replace(day=28) + timedelta(days=5)).strftime("%Y-%m") if nxt else None
    ctx.say(ctx.pick(f"đặt ngân sách {CATEGORY_SAID[cat]} {'tháng sau' if nxt else 'tháng này'} {say_money(amount, ctx.rng)}",
                     f"{'tháng sau' if nxt else 'tháng này'} {ctx.voice.me()} chỉ cho phép tiêu {say_money(amount, ctx.rng)} tiền {CATEGORY_SAID[cat]} thôi, đặt ngân sách đi"))
    ctx.call("expense_tracker.set_budget", category=cat, amount=amount, month=month)


@template("expense_tracker", 0.4)
def expense_delete_last(ctx: Ctx):
    st = expense_state(ctx)
    ctx.install("expense_tracker", st)
    last = st["entries"][-1]
    if sum(e["note"] == last["note"] for e in st["entries"]) > 1:
        raise Skip("same note twice")
    ctx.say(ctx.pick(f"xoá khoản {last['note']} {say_money(last['amount'], ctx.rng)} trong sổ chi tiêu, ghi nhầm rồi",
                     f"khoản {last['note']} lúc nãy ghi sai, xoá đi"))
    ctx.call("expense_tracker.list_entries")
    ctx.call("expense_tracker.delete_entry", entry_id=last["id"])


@template("expense_tracker", 0.4, "ask")
def expense_add_ask(ctx: Ctx):
    ctx.install("expense_tracker", expense_state(ctx))
    cat = ctx.rng.choice(list(SPENDING))
    item = ctx.rng.choice(SPENDING[cat])[0]
    ctx.say(ctx.pick(f"ghi giúp khoản {item} vào sổ chi tiêu", f"thêm khoản chi {item} nha", f"ghi lại vụ {item} hồi nãy"))
    ctx.ask("expense_tracker.add_entry", "amount")


# -- toll_account ---------------------------------------------------------------------------------------------
STATIONS = ["Trạm Pháp Vân - Cầu Giẽ", "Trạm Long Thành", "Trạm TP.HCM - Trung Lương", "Trạm Bắc Thăng Long", "Trạm Dầu Giây", "Trạm Hà Nội - Hải Phòng"]


def _plate(ctx: Ctx) -> str:
    return f"{ctx.rng.choice(['30', '29', '51', '59', '43', '15'])}{ctx.rng.choice('ABEFGHK')}-{ctx.rng.randint(100, 999)}.{ctx.rng.randint(10, 99)}"


def toll_state(ctx: Ctx, n_vehicles=None, balance=None):
    vehicles = [{"id": f"veh_{k + 1:02d}", "plate": _plate(ctx), "type": ctx.pick("car", "truck") if k else "car"}
                for k in range(n_vehicles or ctx.rng.choice([1, 1, 2]))]
    trips = []
    for v in vehicles:
        for _ in range(ctx.rng.randint(1, 4)):
            t = ctx.now - timedelta(days=ctx.rng.randint(0, 6), hours=ctx.rng.randint(0, 9))
            trips.append({"vehicle_id": v["id"], "station": ctx.rng.choice(STATIONS), "time": iso(t.replace(microsecond=0)),
                          "fee": ctx.rng.choice([35000, 40000, 52000, 75000, 105000])})
    trips.sort(key=lambda x: x["time"])
    for i, t in zip(make_ids(ctx, ["trip", "lt"], len(trips)), trips):
        t["id"] = i
    return {"account": {"balance": balance if balance is not None else ctx.rng.choice([35000, 80000, 150000, 420000]), "low_balance_alert": None},
            "vehicles": vehicles, "trips": trips, "topups": []}


@template("toll_account", 0.9)
def toll_balance(ctx: Ctx):
    ctx.install("toll_account", toll_state(ctx))
    ctx.say(ctx.pick("tài khoản thu phí không dừng còn bao nhiêu tiền", "ví ETC còn bao nhiêu", "kiểm tra số dư VETC giúp mình",
                     "tài khoản ePass của xe còn đủ tiền qua trạm không"))
    ctx.call("toll_account.get_account")


@template("toll_account", 1.0)
def toll_topup(ctx: Ctx):
    ctx.install("toll_account", toll_state(ctx))
    amount = ctx.rng.choice([100000, 200000, 300000, 500000, 1000000])
    source, said = ctx.rng.choice([("bank", ctx.pick("từ ngân hàng", "bằng tài khoản ngân hàng")), ("ewallet", ctx.pick("bằng ví", "từ ví điện tử"))])
    ctx.say(ctx.pick(f"nạp {say_money(amount, ctx.rng)} vào tài khoản thu phí không dừng {said}", f"nạp tiền ETC {say_money(amount, ctx.rng)} {said}",
                     f"mai chạy cao tốc, nạp {say_money(amount, ctx.rng)} vô VETC {said}"))
    ctx.call("toll_account.topup", amount=amount, source=source)


@template("toll_account", 0.4, "ask")
def toll_topup_ask(ctx: Ctx):
    ctx.install("toll_account", toll_state(ctx))
    amount = ctx.rng.choice([200000, 500000])
    ctx.say(ctx.pick(f"nạp {say_money(amount, ctx.rng)} vào ETC", f"nạp thêm {say_money(amount, ctx.rng)} tiền thu phí không dừng"))
    ctx.ask("toll_account.topup", "source")


@template("toll_account", 0.6)
def toll_trips(ctx: Ctx):
    st = toll_state(ctx, n_vehicles=2)
    ctx.install("toll_account", st)
    v = ctx.rng.choice(st["vehicles"])
    y = ctx.now - timedelta(days=1)
    ctx.say(ctx.pick(f"từ hôm qua tới giờ xe {v['plate']} qua những trạm nào", f"xe {v['plate']} từ hôm qua bị trừ tiền phí ở trạm nào"))
    ctx.call("toll_account.get_account")
    ctx.call("toll_account.list_trips", vehicle_id=v["id"], from_date=_ymd(y))


@template("toll_account", 0.4)
def toll_alert(ctx: Ctx):
    ctx.install("toll_account", toll_state(ctx))
    th = ctx.rng.choice([50000, 100000, 150000, 200000])
    ctx.say(ctx.pick(f"báo {ctx.voice.me()} khi tài khoản ETC dưới {say_money(th, ctx.rng)}", f"đặt cảnh báo VETC còn dưới {say_money(th, ctx.rng)}"))
    ctx.call("toll_account.set_low_balance_alert", threshold=th)


@template("toll_account", 0.6)
def toll_conditional_topup(ctx: Ctx):
    st = toll_state(ctx)
    ctx.install("toll_account", st)
    th = ctx.rng.choice([100000, 200000])
    amount = ctx.rng.choice([300000, 500000])
    source, said = ctx.rng.choice([("bank", "từ ngân hàng"), ("ewallet", "bằng ví")])
    ctx.say(f"kiểm tra tài khoản ETC, còn dưới {say_money(th, ctx.rng)} thì nạp thêm {say_money(amount, ctx.rng)} {said}")
    ctx.call("toll_account.get_account")
    if st["account"]["balance"] < th:
        ctx.call("toll_account.topup", amount=amount, source=source)


# -- public_services ------------------------------------------------------------------------------------------
PROCEDURES = [("Cấp đổi thẻ căn cước", "Công an phường", 50000, 7, ["làm căn cước", "đổi căn cước", "cấp đổi căn cước"], "căn cước"),
              ("Đăng ký tạm trú", "Công an phường", 15000, 3, ["đăng ký tạm trú", "làm tạm trú"], "tạm trú"),
              ("Cấp hộ chiếu phổ thông", "Phòng Quản lý xuất nhập cảnh", 200000, 8, ["làm hộ chiếu", "làm passport"], "hộ chiếu"),
              ("Đăng ký khai sinh", "UBND phường", 0, 1, ["làm giấy khai sinh cho con", "đăng ký khai sinh"], "khai sinh"),
              ("Cấp phiếu lý lịch tư pháp", "Sở Tư pháp", 200000, 10, ["xin lý lịch tư pháp", "làm lý lịch tư pháp"], "lý lịch tư pháp"),
              ("Đổi giấy phép lái xe", "Sở Giao thông vận tải", 135000, 5, ["đổi bằng lái xe", "đổi giấy phép lái xe"], "giấy phép lái xe"),
              ("Đăng ký kết hôn", "UBND phường", 0, 1, ["đăng ký kết hôn"], "kết hôn")]


def services_state(ctx: Ctx, n_apt=0, n_app=0):
    picks = ctx.rng.sample(PROCEDURES, ctx.rng.randint(4, 7))
    ids = make_ids(ctx, ["tt", "proc", "dvc"], len(picks))
    procs = [{"id": i, "name": n, "agency": a, "fee": f, "days": d} for i, (n, a, f, d, _, _) in zip(ids, picks)]
    apts = [{"id": f"apt_{k + 1:02d}", "procedure_id": procs[k]["id"], "date": _ymd(ctx.now + timedelta(days=ctx.rng.randint(1, 6))),
             "session": ctx.pick("morning", "afternoon"), "status": "booked"} for k in range(n_apt)]
    apps = [{"id": f"hs_{k + 1:03d}", "procedure_id": procs[-1 - k]["id"], "submitted": _ymd(ctx.now - timedelta(days=ctx.rng.randint(2, 9))),
             "status": ctx.pick("processing", "ready", "need_more_documents")} for k in range(n_app)]
    return {"procedures": procs, "appointments": apts, "applications": apps}, picks


@template("public_services", 0.7)
def services_search(ctx: Ctx):
    st, picks = services_state(ctx)
    ctx.install("public_services", st)
    _, _, _, _, verbs, kw = ctx.rng.choice(picks)
    ctx.say(ctx.pick(f"{ctx.rng.choice(verbs)} cần bao lâu, lệ phí bao nhiêu", f"tra cứu thủ tục {kw}", f"thủ tục {kw} làm ở đâu, mất mấy ngày"))
    ctx.call("public_services.search_procedures", query=kw)


@template("public_services", 1.2)
def services_book(ctx: Ctx):
    st, picks = services_state(ctx)
    ctx.install("public_services", st)
    k = ctx.rng.randrange(len(picks))
    verbs, kw = picks[k][4], picks[k][5]
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 4, 6]))
    if day.weekday() >= 5:
        raise Skip("weekend")
    session, said = ctx.rng.choice([("morning", "sáng"), ("afternoon", "chiều")])
    when = f"{said} {say_day(ctx.now, day, ctx.rng)}"
    ctx.say(ctx.pick(f"đặt lịch đi {ctx.rng.choice(verbs)} {when}", f"{when} {ctx.voice.me()} rảnh, đặt lịch hẹn {ctx.rng.choice(verbs)} giúp"))
    ctx.call("public_services.search_procedures", query=kw)
    ctx.call("public_services.book_appointment", procedure_id=st["procedures"][k]["id"], date=_ymd(day), session=session)


@template("public_services", 0.5, "ask")
def services_book_ask(ctx: Ctx):
    st, picks = services_state(ctx)
    ctx.install("public_services", st)
    verbs, kw = ctx.rng.choice(picks)[4:6]
    ctx.say(ctx.pick(f"đặt lịch {ctx.rng.choice(verbs)} giúp {ctx.voice.me()}", f"đặt hẹn ở bộ phận một cửa để {ctx.rng.choice(verbs)}"))
    ctx.call("public_services.search_procedures", query=kw)
    ctx.ask("public_services.book_appointment", "date")


@template("public_services", 0.6)
def services_status(ctx: Ctx):
    st, picks = services_state(ctx, n_app=ctx.rng.choice([1, 2]))
    ctx.install("public_services", st)
    app = ctx.rng.choice(st["applications"])
    kw = next(p[5] for p in picks if p[0] == next(x["name"] for x in st["procedures"] if x["id"] == app["procedure_id"]))
    ctx.say(ctx.pick(f"hồ sơ {kw} của {ctx.voice.me()} tới đâu rồi", f"kiểm tra tình trạng hồ sơ {kw} đã nộp", "xem hồ sơ dịch vụ công xử lý xong chưa"))
    ctx.call("public_services.list_applications")


@template("public_services", 0.5)
def services_cancel(ctx: Ctx):
    st, picks = services_state(ctx, n_apt=1)
    ctx.install("public_services", st)
    kw = picks[0][5]
    ctx.say(ctx.pick(f"huỷ lịch hẹn làm {kw}", f"{ctx.voice.me()} bận rồi, huỷ lịch nộp hồ sơ {kw} đi"))
    ctx.call("public_services.my_appointments")
    ctx.call("public_services.cancel_appointment", appointment_id=st["appointments"][0]["id"])


@template("public_services", 0.5)
def services_book_reminder(ctx: Ctx):
    ctx.require("reminders")
    st, picks = services_state(ctx)
    ctx.install("public_services", st)
    k = ctx.rng.randrange(len(picks))
    day = ctx.now + timedelta(days=ctx.rng.choice([2, 3, 4]))
    if day.weekday() >= 5:
        raise Skip("weekend")
    remind = at(ctx, day - timedelta(days=1), 20)
    ctx.say(f"đặt lịch {ctx.rng.choice(picks[k][4])} sáng {say_day(ctx.now, day, ctx.rng)}, tám giờ tối hôm trước nhắc {ctx.voice.me()} chuẩn bị giấy tờ")
    ctx.call("public_services.search_procedures", query=picks[k][5])
    ctx.call("public_services.book_appointment", procedure_id=st["procedures"][k]["id"], date=_ymd(day), session="morning")
    ctx.call("reminders.create", content="chuẩn bị giấy tờ", time=iso(remind))


# -- lunar_calendar -------------------------------------------------------------------------------------------
def _lunar_today(ctx: Ctx):
    return to_lunar(ctx.now.date())


def _day_word(d: int) -> str:
    return f"mùng {d}" if d <= 10 else f"ngày {d}"


@template("lunar_calendar", 1.0)
def lunar_today(ctx: Ctx):
    ctx.install("lunar_calendar", {})
    ctx.say(ctx.pick("hôm nay là ngày bao nhiêu âm lịch", "nay mùng mấy âm vậy", "hôm nay âm lịch ngày mấy", "xem lịch âm hôm nay"))
    ctx.call("lunar_calendar.solar_to_lunar", date=_ymd(ctx.now))


@template("lunar_calendar", 0.6)
def lunar_of_date(ctx: Ctx):
    ctx.install("lunar_calendar", {})
    d = ctx.now + timedelta(days=ctx.rng.randint(3, 60))
    ctx.say(ctx.pick(f"ngày {d.day} tháng {d.month} là ngày mấy âm lịch", f"{say_day(ctx.now, d, ctx.rng)} là ngày bao nhiêu âm"))
    ctx.call("lunar_calendar.solar_to_lunar", date=_ymd(d))


@template("lunar_calendar", 0.8)
def lunar_full_moon(ctx: Ctx):
    ctx.install("lunar_calendar", {})
    lday, lmonth, lyear, leap = _lunar_today(ctx)
    if leap:
        raise Skip("leap month")
    if ctx.chance(0.6):
        target, said = 15, ctx.pick("rằm tháng này", "ngày rằm tháng này", "mười lăm âm tháng này")
        month, year = lmonth, None
    else:
        target, said = 1, ctx.pick("mùng một tháng sau", "mùng 1 âm tháng tới")
        month, year = (lmonth + 1, None) if lmonth < 12 else (1, lyear + 1)
        if to_solar(1, lmonth + 1 if lmonth < 12 else 1, lyear if lmonth < 12 else lyear + 1) is None:
            raise Skip("leap month next")
    ctx.say(ctx.pick(f"{said} là ngày mấy dương lịch", f"{said} rơi vào thứ mấy", f"xem {said} là ngày nào"))
    ctx.call("lunar_calendar.solar_to_lunar", date=_ymd(ctx.now))
    ctx.call("lunar_calendar.lunar_to_solar", day=target, month=month, year=year)


@template("lunar_calendar", 0.7)
def lunar_reminder(ctx: Ctx):
    ctx.require("reminders")
    ctx.install("lunar_calendar", {})
    lday, lmonth, lyear, leap = _lunar_today(ctx)
    if leap or lday >= 15:
        raise Skip("past the full moon")
    d = to_solar(15, lmonth, lyear)
    hour = ctx.rng.choice([5, 6, 7])
    what = ctx.pick("đi chùa", "thắp hương", "mua hoa quả cúng")
    ctx.say(ctx.pick(f"rằm tháng này nhắc {ctx.voice.me()} {what} lúc {say_time(hour, 0, ctx.rng)}", f"tới ngày rằm tháng này, {say_time(hour, 0, ctx.rng)} nhắc {what}"))
    ctx.call("lunar_calendar.solar_to_lunar", date=_ymd(ctx.now))
    r = ctx.call("lunar_calendar.lunar_to_solar", day=15, month=lmonth)
    assert r["date"] == d.isoformat()
    ctx.call("reminders.create", content=what, time=iso(at(ctx, datetime.combine(d, ctx.now.timetz()), hour)))


@template("lunar_calendar", 0.5)
def lunar_anniversary(ctx: Ctx):
    ctx.install("lunar_calendar", {})
    who = ctx.pick("ông nội", "bà ngoại", "ông ngoại", "bà nội", "cụ")
    lday, lmonth = ctx.rng.randint(1, 29), ctx.rng.randint(1, 12)
    year = _lunar_today(ctx)[2]
    if to_solar(lday, lmonth, year) is None or to_lunar(to_solar(lday, lmonth, year))[:2] != (lday, lmonth):
        raise Skip("no such day")
    ctx.say(ctx.pick(f"giỗ {who} {_day_word(lday)} tháng {lmonth} âm, năm nay là ngày mấy dương lịch",
                     f"{_day_word(lday)} tháng {lmonth} âm lịch năm nay rơi vào ngày nào dương"))
    ctx.call("lunar_calendar.lunar_to_solar", day=lday, month=lmonth)


@template("lunar_calendar", 0.4)
def lunar_next_tet(ctx: Ctx):
    if ctx.now.month < 3:
        raise Skip("lunar year differs from the solar year")
    ctx.install("lunar_calendar", {})
    ctx.say(ctx.pick("Tết năm sau là ngày mấy dương lịch", "mùng một Tết năm sau rơi vào ngày nào", "còn bao lâu nữa tới Tết, Tết năm sau ngày mấy"))
    ctx.call("lunar_calendar.lunar_to_solar", day=1, month=1, year=ctx.now.year + 1)


# -- phone_settings -------------------------------------------------------------------------------------------
TOGGLES = {"wifi": (["bật wifi", "mở wifi lên"], ["tắt wifi"]), "bluetooth": (["bật bluetooth", "mở bluetooth"], ["tắt bluetooth"]),
           "mobile_data": (["bật 4G", "mở dữ liệu di động", "bật data di động"], ["tắt 4G", "tắt dữ liệu di động"]),
           "airplane": (["bật chế độ máy bay", "chuyển sang chế độ máy bay"], ["tắt chế độ máy bay"]),
           "hotspot": (["bật phát wifi", "phát wifi cho máy tính", "bật điểm phát sóng"], ["tắt phát wifi"])}


def settings_state(ctx: Ctx):
    conn = {k: ctx.chance(0.5) for k in TOGGLES}
    if conn["airplane"]:
        conn.update(wifi=False, bluetooth=False, mobile_data=False, hotspot=False)
    return {"connectivity": conn, "sound": {"mode": ctx.pick("ring", "ring", "vibrate", "silent"), "volume": ctx.rng.choice([20, 40, 50, 60, 80])},
            "display": {"brightness": ctx.rng.choice([30, 50, 70, 90]), "dark_mode": ctx.chance(0.5)},
            "battery": {"level": ctx.rng.choice([8, 15, 19, 35, 60, 85]), "saver": False}}


@template("phone_settings", 1.5)
def settings_toggle(ctx: Ctx):
    st = settings_state(ctx)
    ctx.install("phone_settings", st)
    feature = ctx.rng.choice(list(TOGGLES))
    enabled = not st["connectivity"][feature]
    if feature != "airplane" and st["connectivity"]["airplane"] and enabled:
        raise Skip("airplane mode")
    ctx.say(ctx.rng.choice(TOGGLES[feature][0 if enabled else 1]) + ctx.pick("", "", " lên", " giúp mình"))
    ctx.call("phone_settings.set_connectivity", feature=feature, enabled=enabled)


@template("phone_settings", 1.0)
def settings_level(ctx: Ctx):
    ctx.install("phone_settings", settings_state(ctx))
    target = ctx.pick("volume", "brightness")
    level = ctx.rng.choice([0, 10, 20, 30, 40, 50, 60, 70, 80, 100])
    noun = ctx.pick("âm lượng", "tiếng") if target == "volume" else ctx.pick("độ sáng", "độ sáng màn hình")
    ctx.say(ctx.pick(f"chỉnh {noun} {say_int(level, ctx.rng)} phần trăm", f"để {noun} ở mức {say_int(level, ctx.rng)}",
                     f"đặt {noun} {level}%"))
    ctx.call("phone_settings.set_level", target=target, level=level)


@template("phone_settings", 0.6)
def settings_level_relative(ctx: Ctx):
    st = settings_state(ctx)
    ctx.install("phone_settings", st)
    up = ctx.chance(0.5)
    step = ctx.rng.choice([10, 20, 30])
    cur = st["sound"]["volume"]
    level = cur + step if up else cur - step
    if not 0 <= level <= 100:
        raise Skip("out of range")
    ctx.say(ctx.pick(f"{'tăng' if up else 'giảm'} âm lượng {'lên' if up else 'xuống'} thêm {say_int(step, ctx.rng)} nữa",
                     f"{'to' if up else 'nhỏ'} tiếng thêm {step} phần trăm"))
    ctx.call("phone_settings.get_status")
    ctx.call("phone_settings.set_level", target="volume", level=level)


@template("phone_settings", 0.8)
def settings_mode(ctx: Ctx):
    st = settings_state(ctx)
    ctx.install("phone_settings", st)
    mode, said = ctx.rng.choice([("vibrate", ["để điện thoại chế độ rung", "chuyển sang rung"]), ("silent", ["để điện thoại im lặng", "tắt chuông điện thoại"]),
                                 ("do_not_disturb", ["bật không làm phiền", "bật chế độ không làm phiền"]), ("ring", ["bật chuông lại", "mở chuông điện thoại"])])
    if st["sound"]["mode"] == mode:
        raise Skip("already")
    ctx.say(ctx.pick("", "", "đang họp, ", "sắp vào lớp rồi, ", "con đang ngủ, ") + ctx.rng.choice(said))
    ctx.call("phone_settings.set_sound_mode", mode=mode)


@template("phone_settings", 0.6)
def settings_battery_conditional(ctx: Ctx):
    st = settings_state(ctx)
    ctx.install("phone_settings", st)
    th = ctx.rng.choice([20, 30])
    ctx.say(ctx.pick(f"pin dưới {th} phần trăm thì bật tiết kiệm pin", f"xem pin còn bao nhiêu, dưới {th}% thì bật chế độ tiết kiệm pin"))
    ctx.call("phone_settings.get_status")
    if st["battery"]["level"] < th:
        ctx.call("phone_settings.set_battery_saver", enabled=True)


@template("phone_settings", 0.4)
def settings_dnd_alarm(ctx: Ctx):
    ctx.require("alarm")
    st = settings_state(ctx)
    if st["sound"]["mode"] == "do_not_disturb":
        raise Skip("already")
    ctx.install("phone_settings", st)
    hour = ctx.rng.choice([5, 6, 7])
    ctx.say(f"bật không làm phiền rồi đặt báo thức {say_time(hour, 0, ctx.rng)} mai cho {ctx.voice.me()}")
    ctx.call("phone_settings.set_sound_mode", mode="do_not_disturb")
    ctx.call("alarm.create", time=iso(at(ctx, ctx.now + timedelta(days=1), hour)))


# -- timer ----------------------------------------------------------------------------------------------------
LABELS = ["luộc trứng", "nấu cơm", "ủ bột", "ngâm đậu", "nghỉ giải lao", "đắp mặt nạ", "nướng bánh", "hấp cá", "phơi đồ", "học bài"]
DURATIONS = [(1, "một phút"), (3, "ba phút"), (5, "năm phút"), (7, "bảy phút"), (10, "mười phút"), (12, "mười hai phút"), (15, "mười lăm phút"),
             (20, "hai mươi phút"), (25, "25 phút"), (30, "nửa tiếng"), (40, "bốn mươi phút"), (45, "45 phút"), (60, "một tiếng"),
             (90, "một tiếng rưỡi"), (120, "hai tiếng")]


@template("timer", 2.0)
def timer_start(ctx: Ctx):
    ctx.install("timer", {"timers": []})
    label = ctx.pick(*LABELS, None, None)
    if ctx.chance(0.2):
        seconds, said = ctx.rng.choice([(30, "30 giây"), (45, "bốn mươi lăm giây"), (90, "chín mươi giây"), (20, "hai mươi giây")])
        minutes = None
    else:
        minutes, said = ctx.rng.choice(DURATIONS)
        if ctx.chance(0.3) and minutes < 60:
            said = f"{minutes} phút"
        seconds = None
    tail = f" {ctx.pick('để', 'cho')} {label}" if label else ""
    ctx.say(ctx.pick(f"hẹn giờ {said}{tail}", f"đếm ngược {said}{tail}", f"{said} nữa báo {ctx.voice.me()}{', ' + label if label else ''}",
                     f"bấm giờ {said}{tail}"))
    ctx.call("timer.start", minutes=minutes, seconds=seconds, label=label)


@template("timer", 0.4)
def timer_list(ctx: Ctx):
    ends = iso((ctx.now + timedelta(minutes=8)).replace(microsecond=0))
    ctx.install("timer", {"timers": [{"id": "tmr_01", "label": ctx.rng.choice(LABELS), "duration_seconds": 900, "ends_at": ends, "status": "running"}]})
    ctx.say(ctx.pick("hẹn giờ còn bao lâu nữa", "đang có hẹn giờ nào chạy không", "còn mấy phút nữa thì hết giờ"))
    ctx.call("timer.list")


@template("timer", 0.6)
def timer_cancel(ctx: Ctx):
    labels = ctx.rng.sample(LABELS, 2)
    timers = [{"id": f"tmr_{k + 1:02d}", "label": lab, "duration_seconds": 600 * (k + 1),
               "ends_at": iso((ctx.now + timedelta(minutes=5 * (k + 1))).replace(microsecond=0)), "status": "running"} for k, lab in enumerate(labels)]
    ctx.install("timer", {"timers": timers})
    t = ctx.rng.choice(timers)
    ctx.say(ctx.pick(f"huỷ hẹn giờ {t['label']}", f"tắt cái hẹn giờ {t['label']} đi", f"khỏi hẹn giờ {t['label']} nữa"))
    ctx.call("timer.list")
    ctx.call("timer.cancel", timer_id=t["id"])


@template("timer", 0.3, "ask")
def timer_ask(ctx: Ctx):
    ctx.install("timer", {"timers": []})
    label = ctx.rng.choice(LABELS)
    ctx.say(ctx.pick(f"hẹn giờ {label} cho {ctx.voice.me()}", f"bấm giờ giúp mình để {label}"))
    ctx.ask("timer.start", "minutes")


# -- power_outage ---------------------------------------------------------------------------------------------
AREAS = [("phường Linh Trung", "Thủ Đức"), ("phường Dịch Vọng", "Cầu Giấy"), ("phường Tân Phong", "Quận 7"), ("phường An Hải Bắc", "Sơn Trà"),
         ("phường Yên Hoà", "Cầu Giấy"), ("xã Đông Thạnh", "Hóc Môn"), ("phường Thảo Điền", "Thủ Đức"), ("phường Long Biên", "Long Biên")]


def outage_state(ctx: Ctx, area_pick=None, date_pick=None, outage=True):
    outages = []
    for ward, district in AREAS:
        for off in range(0, 4):
            day = ctx.now + timedelta(days=off)
            if (ward, district) == area_pick and _ymd(day) == date_pick:
                if not outage:
                    continue
            elif not ctx.chance(0.15) or ((district == (area_pick or ("", ""))[1]) and _ymd(day) == date_pick):
                continue
            h = ctx.rng.choice([7, 8, 9, 13])
            outages.append({"area": ward, "district": district, "date": _ymd(day), "start": f"{h:02d}:00",
                            "end": f"{h + ctx.rng.choice([3, 4, 8]):02d}:00", "reason": ctx.pick("bảo trì lưới điện", "thay dây dẫn", "sửa chữa trạm biến áp")})
    return {"outages": outages, "subscriptions": []}


@template("power_outage", 1.0)
def outage_check(ctx: Ctx):
    ward, district = ctx.rng.choice(AREAS)
    tomorrow = ctx.chance(0.6)
    day = ctx.now + timedelta(days=1 if tomorrow else 0)
    ctx.install("power_outage", outage_state(ctx, (ward, district), _ymd(day), ctx.chance(0.6)))
    place = district if ctx.chance(0.5) else ward
    ctx.say(ctx.pick(f"{'mai' if tomorrow else 'hôm nay'} {place} có cúp điện không", f"xem lịch cắt điện {place} {'ngày mai' if tomorrow else 'hôm nay'}",
                     f"{'ngày mai' if tomorrow else 'nay'} khu {place} có mất điện không"))
    ctx.call("power_outage.get_outages", area=place, date=_ymd(day))


@template("power_outage", 0.4)
def outage_subscribe(ctx: Ctx):
    ctx.install("power_outage", outage_state(ctx))
    ward, district = ctx.rng.choice(AREAS)
    place = ctx.pick(ward, district)
    ctx.say(ctx.pick(f"đăng ký nhận thông báo cắt điện khu {place}", f"có lịch cúp điện ở {place} thì báo {ctx.voice.me()}"))
    ctx.call("power_outage.subscribe_area", area=place)


@template("power_outage", 0.7)
def outage_reminder(ctx: Ctx):
    ctx.require("reminders")
    ward, district = ctx.rng.choice(AREAS)
    day = ctx.now + timedelta(days=1)
    has = ctx.chance(0.6)
    st = outage_state(ctx, (ward, district), _ymd(day), has)
    ctx.install("power_outage", st)
    before = ctx.rng.choice([30, 60])
    ctx.say(f"mai {ward} có cắt điện không, có thì nhắc {ctx.voice.me()} sạc pin trước {'nửa tiếng' if before == 30 else 'một tiếng'}")
    ctx.call("power_outage.get_outages", area=ward, date=_ymd(day))
    hits = [o for o in st["outages"] if o["area"] == ward and o["date"] == _ymd(day)]
    if len(hits) > 1:
        raise Skip("two outages")
    if hits:
        h = int(hits[0]["start"][:2])
        ctx.call("reminders.create", content="sạc pin", time=iso(at(ctx, day, h) - timedelta(minutes=before)))
