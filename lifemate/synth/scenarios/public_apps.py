"""Scenario templates for the 11 apps of the public test catalog that train does not use (step B).

States follow the docstrings of the apps' simulator code (the copy of their tool definitions and code kept in
`public_tools`; never the public test states or labels). Requests are written from the generated state, and the gold
program uses only what a tool result returned.
"""
from __future__ import annotations

from datetime import timedelta

from . import Ctx, Skip, template
from ..augment import fold
from .common import at, contact, make_ids, messenger, spoken_name
from .vi import iso, say_day, say_int, say_money, say_time

# -- stocks -----------------------------------------------------------------------------------------------
STOCKS = [("VNM", "Vinamilk", 58000, 76000), ("FPT", "FPT", 105000, 145000), ("HPG", "Hòa Phát", 21000, 31000),
          ("VCB", "Vietcombank", 82000, 101000), ("MWG", "Thế Giới Di Động", 48000, 72000), ("VIC", "Vingroup", 38000, 62000),
          ("TCB", "Techcombank", 21000, 29000), ("MSN", "Masan", 62000, 82000), ("SSI", "Chứng khoán SSI", 24000, 36000),
          ("GAS", "PV Gas", 66000, 86000), ("ACB", "ACB", 22000, 29000), ("VJC", "Vietjet", 92000, 112000),
          ("MBB", "MB Bank", 19000, 27000), ("REE", "REE", 58000, 72000)]


def stocks_state(ctx: Ctx, n_quotes=(6, 11), n_hold=(1, 4)):
    picks = ctx.rng.sample(STOCKS, ctx.rng.randint(*n_quotes))
    quotes = []
    for sym, name, lo, hi in picks:
        price = ctx.rng.randrange(lo, hi, 100)
        quotes.append({"symbol": sym, "name": name, "price": price, "change_pct": round(ctx.rng.uniform(-4, 4), 2)})
    if ctx.chance(0.4):
        quotes.append({"symbol": "VN30", "name": "Chỉ số VN30", "price": ctx.rng.randrange(1280, 1480), "change_pct": round(ctx.rng.uniform(-2, 2), 2)})
    held = ctx.rng.sample([q for q in quotes if q["symbol"] != "VN30"], ctx.rng.randint(*n_hold))
    holdings = [{"symbol": q["symbol"], "name": q["name"], "quantity": ctx.rng.choice([100, 200, 300, 500, 1000, 1500]),
                 "avg_price": int(q["price"] * ctx.rng.uniform(0.8, 1.15) // 100 * 100), "price": q["price"]} for q in held]
    return {"holdings": holdings, "orders": [], "alerts": [], "quotes": quotes}


def _say_symbol(ctx: Ctx, q: dict) -> str:
    if ctx.chance(0.25) and q["name"] != q["symbol"]:
        return f"{ctx.pick('cổ phiếu', 'mã')} {q['symbol']} của {q['name']}" if ctx.chance(0.3) else f"cổ phiếu {q['name']}"
    return f"{ctx.pick('mã', 'cổ phiếu', 'mã cổ phiếu', '')} {q['symbol']}".strip()


@template("stocks")
def stocks_quote(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice(st["quotes"])
    s = _say_symbol(ctx, q)
    ctx.say(ctx.pick(f"giá {s} hôm nay bao nhiêu", f"xem giá {s} {ctx.voice.please()}", f"{s} giờ đang giá mấy",
                     f"kiểm tra giá {s}", f"{s} hôm nay lên hay xuống vậy"))
    ctx.call("stocks.get_quote", symbol=q["symbol"])


@template("stocks", 0.6)
def stocks_compare(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    a, b = ctx.rng.sample([q for q in st["quotes"] if q["symbol"] != "VN30"], 2)
    ctx.say(ctx.pick(f"so sánh giá {a['symbol']} với {b['symbol']} hôm nay", f"xem giá hai mã {a['symbol']} và {b['symbol']}",
                     f"{a['symbol']} với {b['symbol']} mã nào tăng mạnh hơn hôm nay"))
    ctx.call("stocks.get_quote", symbol=a["symbol"])
    ctx.call("stocks.get_quote", symbol=b["symbol"])


@template("stocks")
def stocks_portfolio(ctx: Ctx):
    ctx.install("stocks", stocks_state(ctx))
    ctx.say(ctx.pick("danh mục chứng khoán của tôi giờ thế nào", "tôi đang nắm những cổ phiếu nào", "xem danh mục đầu tư",
                     "tổng giá trị cổ phiếu tôi đang có là bao nhiêu", f"kiểm tra danh mục cổ phiếu {ctx.voice.please()}"))
    ctx.call("stocks.get_portfolio")


@template("stocks", 1.2)
def stocks_buy(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice([q for q in st["quotes"] if q["symbol"] != "VN30"])
    qty = ctx.rng.choice([100, 100, 200, 300, 500, 1000])
    s = _say_symbol(ctx, q)
    if ctx.chance(0.5):
        price = int(q["price"] * ctx.rng.uniform(0.95, 1.0) // 100 * 100)
        ctx.say(ctx.pick(f"đặt lệnh mua {say_int(qty, ctx.rng)} {s} giá {say_money(price, ctx.rng)}",
                         f"mua {say_int(qty, ctx.rng)} cổ {q['symbol']} ở giá {say_money(price, ctx.rng)}",
                         f"đặt mua {s}, {say_int(qty, ctx.rng)} cổ, giá {say_money(price, ctx.rng)} một cổ"))
        ctx.call("stocks.place_order", symbol=q["symbol"], side="buy", quantity=qty, price=price)
    else:
        ctx.say(ctx.pick(f"mua {say_int(qty, ctx.rng)} cổ phiếu {q['symbol']} giá thị trường",
                         f"đặt lệnh mua {say_int(qty, ctx.rng)} {s}", f"mua cho {ctx.voice.me()} {say_int(qty, ctx.rng)} cổ {q['symbol']}"))
        ctx.call("stocks.place_order", symbol=q["symbol"], side="buy", quantity=qty)


@template("stocks")
def stocks_sell_all(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    h = ctx.rng.choice(st["holdings"])
    ctx.say(ctx.pick(f"bán hết cổ phiếu {h['symbol']} {ctx.voice.me()} đang có", f"bán sạch mã {h['symbol']} trong danh mục",
                     f"chốt lời toàn bộ {h['symbol']} đi", f"xả hết {h['symbol']} giúp tôi"))
    ctx.call("stocks.get_portfolio")
    ctx.call("stocks.place_order", symbol=h["symbol"], side="sell", quantity=h["quantity"])


@template("stocks", 0.7)
def stocks_sell_half(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    h = ctx.rng.choice([h for h in st["holdings"] if h["quantity"] % 200 == 0] or st["holdings"])
    if h["quantity"] % 2:
        raise Skip("odd quantity")
    ctx.say(ctx.pick(f"bán một nửa số cổ phiếu {h['symbol']} đang có", f"bán bớt một nửa mã {h['symbol']} trong danh mục"))
    ctx.call("stocks.get_portfolio")
    ctx.call("stocks.place_order", symbol=h["symbol"], side="sell", quantity=h["quantity"] // 2)


@template("stocks")
def stocks_alert(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice([q for q in st["quotes"] if q["symbol"] != "VN30"])
    up = ctx.chance(0.5)
    price = int(q["price"] * (1.08 if up else 0.92) // 1000 * 1000)
    word = ctx.pick("lên trên", "vượt", "vượt qua") if up else ctx.pick("xuống dưới", "rớt xuống dưới", "giảm dưới")
    ctx.say(ctx.pick(f"báo {ctx.voice.me()} khi {q['symbol']} {word} {say_money(price, ctx.rng)}",
                     f"đặt cảnh báo giá {q['symbol']} {word} {say_money(price, ctx.rng)}",
                     f"khi nào cổ phiếu {q['symbol']} {word} {say_money(price, ctx.rng)} thì báo {ctx.voice.me()}"))
    ctx.call("stocks.set_price_alert", symbol=q["symbol"], price=price, direction="above" if up else "below")


@template("stocks")
def stocks_conditional_buy(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice([q for q in st["quotes"] if q["symbol"] != "VN30"])
    below = ctx.chance(0.5)
    limit = int(q["price"] * ctx.rng.choice([0.95, 1.05]) // 1000 * 1000)
    qty = ctx.rng.choice([100, 200, 500])
    cond = f"dưới {say_money(limit, ctx.rng)}" if below else f"trên {say_money(limit, ctx.rng)}"
    ctx.say(ctx.pick(f"nếu {q['symbol']} đang {cond} thì mua {say_int(qty, ctx.rng)} cổ, không thì thôi",
                     f"xem {q['symbol']}, giá {cond} thì đặt mua {say_int(qty, ctx.rng)} cổ phiếu"))
    ctx.call("stocks.get_quote", symbol=q["symbol"])
    if (q["price"] < limit) if below else (q["price"] > limit):
        ctx.call("stocks.place_order", symbol=q["symbol"], side="buy", quantity=qty)


@template("stocks", 0.8, "ask")
def stocks_ask_quantity(ctx: Ctx):
    st = stocks_state(ctx)
    ctx.install("stocks", st)
    q = ctx.rng.choice([q for q in st["quotes"] if q["symbol"] != "VN30"])
    ctx.say(ctx.pick(f"mua thêm cổ phiếu {q['symbol']} {ctx.voice.please()}", f"đặt lệnh mua {q['symbol']}",
                     f"vào thêm ít {q['symbol']} đi"))
    ctx.ask("stocks.place_order", "quantity")


# -- translator ---------------------------------------------------------------------------------------------
LANGS = {"en": ["tiếng Anh"], "ja": ["tiếng Nhật"], "ko": ["tiếng Hàn"], "zh": ["tiếng Trung", "tiếng Hoa"],
         "fr": ["tiếng Pháp"], "vi": ["tiếng Việt"]}
PHRASES = {
    "cảm ơn bạn rất nhiều": {"en": "Thank you very much", "ja": "どうもありがとうございます", "ko": "정말 감사합니다", "zh": "非常感谢你", "fr": "Merci beaucoup"},
    "nhà vệ sinh ở đâu": {"en": "Where is the restroom?", "ja": "トイレはどこですか", "ko": "화장실이 어디예요?", "zh": "洗手间在哪里？", "fr": "Où sont les toilettes ?"},
    "tôi bị dị ứng hải sản": {"en": "I am allergic to seafood", "ja": "私はシーフードアレルギーです", "ko": "저는 해산물 알레르기가 있어요", "zh": "我对海鲜过敏", "fr": "Je suis allergique aux fruits de mer"},
    "cho tôi xin hóa đơn": {"en": "Could I have the bill, please?", "ja": "お会計をお願いします", "ko": "계산서 주세요", "zh": "请给我账单", "fr": "L'addition, s'il vous plaît"},
    "cái này bao nhiêu tiền": {"en": "How much is this?", "ja": "これはいくらですか", "ko": "이거 얼마예요?", "zh": "这个多少钱？", "fr": "Combien ça coûte ?"},
    "chúc mừng sinh nhật": {"en": "Happy birthday", "ja": "お誕生日おめでとう", "ko": "생일 축하해요", "zh": "生日快乐", "fr": "Joyeux anniversaire"},
    "hẹn gặp lại bạn vào tuần sau": {"en": "See you next week", "ja": "また来週会いましょう", "ko": "다음 주에 만나요", "zh": "下周见", "fr": "À la semaine prochaine"},
    "tôi đang bị lạc đường": {"en": "I am lost", "ja": "道に迷いました", "ko": "길을 잃었어요", "zh": "我迷路了", "fr": "Je suis perdu"},
    "làm ơn gọi taxi giúp tôi": {"en": "Please call a taxi for me", "ja": "タクシーを呼んでください", "ko": "택시 좀 불러 주세요", "zh": "请帮我叫出租车", "fr": "Appelez-moi un taxi, s'il vous plaît"},
    "chúc bạn thượng lộ bình an": {"en": "Have a safe trip", "ja": "道中ご無事で", "ko": "안전한 여행 되세요", "zh": "一路平安", "fr": "Bon voyage"},
    "cuộc họp dời sang chiều mai": {"en": "The meeting is moved to tomorrow afternoon", "ja": "会議は明日の午後に変更になりました", "ko": "회의가 내일 오후로 변경되었어요", "zh": "会议改到明天下午", "fr": "La réunion est reportée à demain après-midi"},
    "em yêu anh": {"en": "I love you", "ja": "愛してる", "ko": "사랑해요", "zh": "我爱你", "fr": "Je t'aime"},
}
REVERSE = {"good morning": "chào buổi sáng", "where is the train station": "ga tàu ở đâu", "nice to meet you": "rất vui được gặp bạn",
           "the package will arrive tomorrow": "gói hàng sẽ đến vào ngày mai"}


def translator_state(ctx: Ctx):
    entries = [{"text": vi, "to_lang": lang, "translation": tr} for vi, d in PHRASES.items() for lang, tr in d.items()]
    entries += [{"text": en, "to_lang": "vi", "translation": vi} for en, vi in REVERSE.items()]
    return {"dictionary": entries} if ctx.chance(0.85) else {}


@template("translator", 1.4)
def translate(ctx: Ctx):
    ctx.install("translator", translator_state(ctx))
    text = ctx.rng.choice(list(PHRASES))
    lang = ctx.rng.choice(["en", "en", "ja", "ko", "zh", "fr"])
    name = ctx.rng.choice(LANGS[lang])
    ctx.say(ctx.pick(f"dịch câu {text} sang {name}", f"câu '{text}' {name} nói sao", f"{name} của câu {text} là gì",
                     f"dịch giúp {ctx.voice.me()} sang {name}: {text}", f"nói '{text}' bằng {name} thế nào"))
    if ctx.chance(0.2):
        ctx.text = ctx.text.replace(f"sang {name}", f"từ tiếng Việt sang {name}", 1)
        ctx.call("translator.translate", text=text, to_lang=lang, from_lang="vi" if "từ tiếng Việt" in ctx.text else None)
    else:
        ctx.call("translator.translate", text=text, to_lang=lang)


@template("translator", 0.5)
def translate_to_vietnamese(ctx: Ctx):
    ctx.install("translator", translator_state(ctx))
    text, _ = ctx.rng.choice(list(REVERSE.items()))
    ctx.say(ctx.pick(f"câu {text} nghĩa là gì", f"dịch '{text}' ra tiếng Việt", f"dịch câu tiếng Anh {text} sang tiếng Việt"))
    ctx.call("translator.translate", text=text, to_lang="vi", from_lang="en" if "tiếng Anh" in ctx.text else None)


@template("translator", 1.0)
def translate_and_send(ctx: Ctx):
    ctx.install("translator", translator_state(ctx))
    who, send, verb = messenger(ctx)
    text = ctx.rng.choice(list(PHRASES))
    lang = ctx.rng.choice(["en", "ja", "ko", "zh", "fr"])
    name = ctx.rng.choice(LANGS[lang])
    ctx.say(ctx.pick(f"dịch câu {text} sang {name} rồi {verb} {who}", f"{verb} {who} câu '{text}' bằng {name}"))
    r = ctx.call("translator.translate", text=text, to_lang=lang)
    send(r["translation"])


@template("translator", 0.6, "ask")
def translate_ask_language(ctx: Ctx):
    ctx.install("translator", translator_state(ctx))
    text = ctx.rng.choice(list(PHRASES))
    ctx.say(ctx.pick(f"dịch giúp {ctx.voice.me()} câu {text}", f"câu '{text}' dịch ra sao", f"dịch câu này: {text}"))
    ctx.ask("translator.translate", "to_lang")


# -- grocery ------------------------------------------------------------------------------------------------
GROCERY = [("Trứng gà ta vỉ 10 quả", "trứng", "vỉ", 36000, ["trứng gà"]), ("Trứng vịt vỉ 10 quả", "trứng", "vỉ", 38000, ["trứng vịt"]),
           ("Sữa tươi Vinamilk không đường 1L", "sữa", "hộp", 32000, ["sữa tươi vinamilk"]),
           ("Sữa tươi TH true milk 1L", "sữa", "hộp", 35000, ["sữa tươi TH"]), ("Rau muống", "rau", "bó", 10000, ["rau muống"]),
           ("Cải ngọt", "rau", "bó", 12000, ["cải ngọt"]), ("Thịt ba chỉ heo 500g", "thịt", "khay", 78000, ["thịt ba chỉ"]),
           ("Thịt bò thăn 300g", "thịt", "khay", 115000, ["thịt bò"]), ("Cá basa phi lê 500g", "cá", "khay", 56000, ["cá basa"]),
           ("Gạo ST25 túi 5kg", "gạo", "túi", 185000, ["gạo ST25", "gạo"]), ("Nước mắm Nam Ngư 500ml", "gia vị", "chai", 28000, ["nước mắm"]),
           ("Dầu ăn Neptune 1L", "gia vị", "chai", 54000, ["dầu ăn"]), ("Mì Hảo Hảo thùng 30 gói", "đồ khô", "thùng", 118000, ["mì Hảo Hảo", "mì tôm"]),
           ("Chuối già", "trái cây", "nải", 30000, ["chuối"]), ("Táo Envy 1kg", "trái cây", "kg", 125000, ["táo"]),
           ("Cà chua 1kg", "rau", "kg", 26000, ["cà chua"]), ("Đậu phụ", "đồ tươi", "bìa", 5000, ["đậu phụ", "đậu hũ"]),
           ("Nước suối Lavie thùng 24 chai", "đồ uống", "thùng", 96000, ["nước suối"]), ("Sữa chua Vinamilk lốc 4 hộp", "sữa", "lốc", 27000, ["sữa chua"]),
           ("Tôm sú 500g", "hải sản", "khay", 165000, ["tôm sú", "tôm"]), ("Hành lá", "rau", "bó", 5000, ["hành lá"]),
           ("Bánh mì sandwich", "bánh", "gói", 26000, ["bánh mì sandwich"]), ("Cà phê G7 hộp 18 gói", "đồ uống", "hộp", 52000, ["cà phê G7"])]


def grocery_state(ctx: Ctx, must=()):
    items = list(must) + ctx.rng.sample([g for g in GROCERY if g not in must], ctx.rng.randint(8, 14))
    ctx.rng.shuffle(items)
    ids = make_ids(ctx, ["gp", "prd", "sku", "g"], len(items))
    products = [{"id": i, "name": n, "price": p, "unit": u, "category": c, "in_stock": ctx.rng.random() > 0.06}
                for i, (n, c, u, p, _) in zip(ids, items)]
    return {"products": products, "cart": [], "orders": []}


def _grocery_pick(ctx: Ctx, st: dict, unique=True):
    by_name = {p["name"]: p for p in st["products"]}
    options = []
    for n, c, u, p, spoken in GROCERY:
        if n in by_name and by_name[n]["in_stock"]:
            for s in spoken:
                hits = [x for x in st["products"] if fold(s) in fold(x["name"] + " " + x["category"])]
                if (len(hits) == 1) == unique:
                    options.append((by_name[n], s, u))
    if not options:
        raise Skip("no grocery product")
    return ctx.rng.choice(options)


@template("grocery", 0.7)
def grocery_search(ctx: Ctx):
    st = grocery_state(ctx)
    ctx.install("grocery", st)
    p, s, _ = _grocery_pick(ctx, st)
    ctx.say(ctx.pick(f"trên app đi chợ có bán {s} không", f"tìm {s} trên đi chợ online", f"xem {s} bên siêu thị online giá bao nhiêu"))
    ctx.call("grocery.search", query=s)


@template("grocery", 1.2)
def grocery_add(ctx: Ctx):
    st = grocery_state(ctx)
    ctx.install("grocery", st)
    p, s, unit = _grocery_pick(ctx, st)
    qty = ctx.rng.choice([1, 2, 2, 3, 4, 5])
    ctx.say(ctx.pick(f"thêm {say_int(qty, ctx.rng, 0.8)} {unit} {s} vào giỏ đi chợ", f"cho {say_int(qty, ctx.rng, 0.8)} {unit} {s} vào giỏ hàng",
                     f"bỏ vào giỏ {say_int(qty, ctx.rng, 0.8)} {unit} {s} bên đi chợ online"))
    r = ctx.call("grocery.search", query=s)
    ctx.call("grocery.add_to_cart", product_id=r["products"][0]["id"], quantity=qty)


@template("grocery", 1.5)
def grocery_buy(ctx: Ctx):
    st = grocery_state(ctx)
    ctx.install("grocery", st)
    p, s, unit = _grocery_pick(ctx, st)
    qty = ctx.rng.choice([1, 1, 2, 3])
    when = None
    tail = ""
    if ctx.chance(0.35):
        day = ctx.now + timedelta(days=ctx.rng.choice([0, 1]))
        hour = ctx.rng.choice([8, 9, 17, 18, 19])
        when = at(ctx, day, hour)
        if when <= ctx.now:
            when += timedelta(days=1)
        tail = f", giao lúc {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, when, ctx.rng)}"
    ctx.say(ctx.pick(f"đặt mua {say_int(qty, ctx.rng, 0.8)} {unit} {s} trên đi chợ online{tail}",
                     f"đi chợ online mua {say_int(qty, ctx.rng, 0.8)} {unit} {s} rồi đặt hàng luôn{tail}",
                     f"mua {say_int(qty, ctx.rng, 0.8)} {unit} {s} giao tận nhà{tail}"))
    r = ctx.call("grocery.search", query=s)
    ctx.call("grocery.add_to_cart", product_id=r["products"][0]["id"], quantity=qty)
    ctx.call("grocery.checkout", delivery_time=iso(when) if when else None)


@template("grocery", 1.0)
def grocery_buy_two(ctx: Ctx):
    st = grocery_state(ctx)
    ctx.install("grocery", st)
    a = _grocery_pick(ctx, st)
    b = _grocery_pick(ctx, st)
    if a[0]["id"] == b[0]["id"]:
        raise Skip("same product")
    qa, qb = ctx.rng.choice([1, 2]), ctx.rng.choice([1, 2, 3])
    ctx.say(ctx.pick(f"đi chợ online mua {say_int(qa, ctx.rng, 0.8)} {a[2]} {a[1]} với {say_int(qb, ctx.rng, 0.8)} {b[2]} {b[1]} rồi đặt luôn",
                     f"đặt giúp {say_int(qa, ctx.rng, 0.8)} {a[2]} {a[1]} và {say_int(qb, ctx.rng, 0.8)} {b[2]} {b[1]} giao về nhà"))
    for (p, s, _), q in ((a, qa), (b, qb)):
        r = ctx.call("grocery.search", query=s)
        ctx.call("grocery.add_to_cart", product_id=r["products"][0]["id"], quantity=q)
    ctx.call("grocery.checkout")


@template("grocery", 0.6)
def grocery_checkout_cart(ctx: Ctx):
    st = grocery_state(ctx)
    p = ctx.rng.choice([x for x in st["products"] if x["in_stock"]])
    st["cart"] = [{"product_id": p["id"], "name": p["name"], "price": p["price"], "quantity": ctx.rng.randint(1, 3)}]
    ctx.install("grocery", st)
    ctx.say(ctx.pick("đặt hết giỏ đi chợ online đi", "thanh toán giỏ hàng đi chợ giúp tôi", "chốt đơn giỏ hàng siêu thị online"))
    ctx.call("grocery.checkout")


@template("grocery", 0.6, "ask")
def grocery_ask_product(ctx: Ctx):
    milk = ctx.chance(0.5)
    pair, s, unit = ([GROCERY[2], GROCERY[3]], "sữa tươi", "hộp") if milk else ([GROCERY[0], GROCERY[1]], "trứng", "vỉ")
    st = grocery_state(ctx, must=pair)
    for p in st["products"]:
        p["in_stock"] = True
    ctx.install("grocery", st)
    hits = [p for p in st["products"] if fold(s) in fold(p["name"] + " " + p["category"])]
    if len(hits) < 2:
        raise Skip("not ambiguous")
    ctx.say(ctx.pick(f"mua {ctx.pick('hai', 'một', 'ba')} {unit} {s} trên đi chợ online", f"thêm {s} vào giỏ đi chợ"))
    ctx.call("grocery.search", query=s)
    ctx.ask("grocery.add_to_cart", "product_id")


# -- recipes ------------------------------------------------------------------------------------------------
RECIPES = [
    ("Canh chua cá lóc", ["canh", "miền Nam"], 4, [("cá lóc", 500, "g"), ("dứa", 1, "lát"), ("cà chua", 2, "quả"), ("giá đỗ", 100, "g")]),
    ("Phở bò", ["phở", "bò"], 2, [("bánh phở", 400, "g"), ("thịt bò", 300, "g"), ("hành lá", 2, "nhánh")]),
    ("Bún chả", ["bún", "Hà Nội"], 4, [("bún", 1, "kg"), ("thịt ba chỉ", 500, "g"), ("thịt nạc vai", 300, "g")]),
    ("Gà kho gừng", ["gà", "kho"], 4, [("thịt gà", 600, "g"), ("gừng", 1, "củ"), ("nước mắm", 3, "thìa")]),
    ("Thịt kho trứng", ["thịt", "kho", "Tết"], 4, [("thịt ba chỉ", 600, "g"), ("trứng vịt", 6, "quả"), ("nước dừa", 500, "ml")]),
    ("Rau muống xào tỏi", ["rau", "xào"], 2, [("rau muống", 1, "bó"), ("tỏi", 5, "tép")]),
    ("Súp bí đỏ", ["súp", "bí đỏ"], 2, [("bí đỏ", 400, "g"), ("sữa tươi", 200, "ml"), ("hành tây", 1, "củ")]),
    ("Bánh xèo", ["bánh", "miền Nam"], 4, [("bột bánh xèo", 400, "g"), ("tôm", 300, "g"), ("giá đỗ", 200, "g")]),
    ("Cá kho tộ", ["cá", "kho"], 3, [("cá basa", 500, "g"), ("nước màu", 2, "thìa"), ("tiêu", 1, "thìa")]),
    ("Đậu phụ sốt cà chua", ["đậu phụ", "chay"], 2, [("đậu phụ", 4, "bìa"), ("cà chua", 3, "quả")]),
    ("Trứng chiên thịt bằm", ["trứng", "nhanh"], 2, [("trứng gà", 4, "quả"), ("thịt băm", 150, "g")]),
    ("Gỏi cuốn tôm thịt", ["gỏi", "cuốn"], 4, [("bánh tráng", 20, "cái"), ("tôm", 300, "g"), ("bún", 300, "g"), ("rau sống", 1, "bó")]),
    ("Bò lúc lắc", ["bò", "xào"], 2, [("thịt bò thăn", 400, "g"), ("ớt chuông", 1, "quả"), ("hành tây", 1, "củ")]),
]


def recipes_state(ctx: Ctx):
    picks = ctx.rng.sample(RECIPES, ctx.rng.randint(6, 11))
    ids = make_ids(ctx, ["rcp", "r", "recipe"], len(picks))
    recipes = [{"id": i, "name": n, "tags": t, "servings": sv, "time_min": ctx.rng.choice([20, 30, 45, 60, 90]),
                "ingredients": [{"name": a, "quantity": q, "unit": u} for a, q, u in ing],
                "steps": [f"Sơ chế {ing[0][0]}", "Nấu theo công thức", "Nêm nếm vừa ăn"]}
               for i, (n, t, sv, ing) in zip(ids, picks)]
    saved = []
    return {"recipes": recipes, "saved": saved}


def _recipe(ctx: Ctx, st):
    r = ctx.rng.choice(st["recipes"])
    return r, r["name"][:1].lower() + r["name"][1:]


@template("recipes")
def recipes_search(ctx: Ctx):
    st = recipes_state(ctx)
    ctx.install("recipes", st)
    r, s = _recipe(ctx, st)
    if ctx.chance(0.4):
        n = ctx.rng.choice([2, 3, 4, 5, 6, 8])
        ctx.say(ctx.pick(f"tìm công thức {s} cho {say_int(n, ctx.rng, 0.8)} người ăn", f"nấu {s} cho {say_int(n, ctx.rng, 0.8)} người thì cần bao nhiêu nguyên liệu"))
        ctx.call("recipes.search", query=s, servings=n)
    else:
        ctx.say(ctx.pick(f"tìm công thức {s}", f"có công thức nấu {s} không", f"tìm món {s} trong app nấu ăn"))
        ctx.call("recipes.search", query=s)


@template("recipes")
def recipes_get(ctx: Ctx):
    st = recipes_state(ctx)
    ctx.install("recipes", st)
    r, s = _recipe(ctx, st)
    ctx.say(ctx.pick(f"xem cách làm {s} từng bước", f"mở công thức {s} xem các bước nấu", f"hướng dẫn {ctx.voice.me()} nấu {s} chi tiết"))
    res = ctx.call("recipes.search", query=s)
    ctx.call("recipes.get", recipe_id=res["recipes"][0]["id"])


@template("recipes")
def recipes_save(ctx: Ctx):
    st = recipes_state(ctx)
    ctx.install("recipes", st)
    r, s = _recipe(ctx, st)
    ctx.say(ctx.pick(f"lưu công thức {s} lại", f"tìm món {s} rồi lưu vào mục đã lưu", f"lưu giúp {ctx.voice.me()} công thức {s} để mai nấu"))
    res = ctx.call("recipes.search", query=s)
    ctx.call("recipes.save", recipe_id=res["recipes"][0]["id"])


@template("recipes", 1.0)
def recipes_to_shopping_list(ctx: Ctx):
    ctx.require("shopping_list")
    st = recipes_state(ctx)
    ctx.install("recipes", st)
    r, s = _recipe(ctx, st)
    ing = r["ingredients"]
    if len(ing) > 3:
        raise Skip("too many ingredients")
    ctx.say(ctx.pick(f"tìm công thức {s} rồi thêm nguyên liệu vào danh sách đi chợ",
                     f"thêm hết nguyên liệu món {s} vào danh sách mua sắm"))
    ctx.call("recipes.search", query=s)
    for i in ing:
        ctx.call("shopping_list.add", name=i["name"])


# -- public transit -----------------------------------------------------------------------------------------
ROUTES = {
    "hn": [("Tuyến 32", "bus", ["Nhổn", "Cầu Diễn", "Mai Dịch", "Cầu Giấy", "Kim Mã", "Giáp Bát"]),
           ("Tuyến 09", "bus", ["Bờ Hồ", "Tràng Thi", "Văn Miếu", "Cầu Giấy", "Đại học Quốc gia"]),
           ("Metro 2A", "metro", ["Cát Linh", "La Thành", "Thái Hà", "Láng", "Thượng Đình", "Hà Đông"]),
           ("Tuyến 86", "bus", ["Ga Hà Nội", "Bờ Hồ", "Long Biên", "Sân bay Nội Bài"]),
           ("Tuyến 34", "bus", ["Mỹ Đình", "Hồ Tùng Mậu", "Cầu Giấy", "Láng Hạ", "Hồ Gươm"])],
    "hcm": [("Metro số 1", "metro", ["Bến Thành", "Nhà hát Thành phố", "Ba Son", "Văn Thánh", "Thảo Điền", "Rạch Chiếc", "Thủ Đức", "Suối Tiên"]),
            ("Tuyến 19", "bus", ["Bến Thành", "Hàng Xanh", "Thủ Đức", "Đại học Quốc gia"]),
            ("Tuyến 152", "bus", ["Khu dân cư Trung Sơn", "Bến Thành", "Sân bay Tân Sơn Nhất"]),
            ("Tuyến 56", "bus", ["Chợ Lớn", "Lý Thường Kiệt", "Đại học Bách khoa", "Bến xe Miền Đông"])],
}


def transit_state(ctx: Ctx):
    city = "hcm" if "hồ chí minh" in fold(ctx.profile.get("city") or "") or "hcm" in fold(ctx.profile.get("city") or "") \
        else ctx.pick("hn", "hcm")
    picks = ROUTES[city]
    ids = make_ids(ctx, ["rt", "route", "bus"], len(picks))
    routes = [{"id": i, "name": n, "type": t, "stops": s, "fare": 7000 if t == "bus" else ctx.pick(12000, 15000),
               "duration_min": 10 * len(s), "headway_min": ctx.pick(10, 15, 20)} for i, (n, t, s) in zip(ids, picks)]
    if ctx.chance(0.5) and ctx.profile.get("home_address"):
        r = ctx.rng.choice(routes)
        r["aliases"] = {"nhà": r["stops"][0], ctx.profile["home_address"]: r["stops"][0]}
    deps = []
    for r in routes:
        for stop in ctx.rng.sample(r["stops"], min(2, len(r["stops"]))):
            t = at(ctx, ctx.now, ctx.now.hour) + timedelta(minutes=ctx.rng.choice([5, 12, 20, 35]))
            for k in range(2):
                deps.append({"stop": stop, "route": r["id"], "time": t.strftime("%H:%M")})
                t += timedelta(minutes=r["headway_min"])
    return {"card_balance": ctx.rng.choice([0, 15000, 42000, 120000]), "routes": routes, "departures": deps, "topups": []}


@template("public_transit", 1.2)
def transit_route(ctx: Ctx):
    st = transit_state(ctx)
    ctx.install("public_transit", st)
    r = ctx.rng.choice(st["routes"])
    a, b = ctx.rng.sample(r["stops"], 2)
    origin = a
    if r.get("aliases") and ctx.chance(0.5):
        origin = ctx.profile["home_address"]
        a_said = "nhà"
    else:
        a_said = a
    ctx.say(ctx.pick(f"đi xe buýt từ {a_said} đến {b} thì đi tuyến nào", f"tìm đường đi bằng xe buýt hoặc metro từ {a_said} tới {b}",
                     f"từ {a_said} qua {b} đi phương tiện công cộng sao", f"có tuyến nào từ {a_said} đi {b} không"))
    ctx.call("public_transit.find_routes", origin=origin, destination=b)


@template("public_transit", 1.0)
def transit_next(ctx: Ctx):
    st = transit_state(ctx)
    ctx.install("public_transit", st)
    d = ctx.rng.choice(st["departures"])
    route = next(r for r in st["routes"] if r["id"] == d["route"])
    num = route["name"].replace("Tuyến ", "")
    if ctx.chance(0.5):
        said = f"xe {num}" if route["type"] == "bus" else route["name"].lower()
        ctx.say(ctx.pick(f"chuyến {said} tiếp theo ở trạm {d['stop']} mấy giờ", f"{said} sắp tới trạm {d['stop']} chưa"))
        ctx.call("public_transit.next_departures", stop=d["stop"], route=num if route["type"] == "bus" else route["name"])
    else:
        ctx.say(ctx.pick(f"ở trạm {d['stop']} sắp có chuyến nào", f"xem giờ xe chạy ở trạm {d['stop']}"))
        ctx.call("public_transit.next_departures", stop=d["stop"])


@template("public_transit", 0.8)
def transit_topup(ctx: Ctx):
    ctx.install("public_transit", transit_state(ctx))
    amount = ctx.rng.choice([50000, 100000, 100000, 200000, 150000])
    ctx.say(ctx.pick(f"nạp {say_money(amount, ctx.rng)} vào thẻ xe buýt", f"nạp thẻ đi metro {say_money(amount, ctx.rng)}",
                     f"thẻ xe buýt hết tiền rồi, nạp {say_money(amount, ctx.rng)}"))
    ctx.call("public_transit.topup_card", amount=amount)


@template("public_transit", 0.5, "ask")
def transit_topup_ask(ctx: Ctx):
    ctx.install("public_transit", transit_state(ctx))
    ctx.say(ctx.pick("nạp tiền vào thẻ xe buýt", "nạp thêm tiền thẻ metro", "thẻ đi xe buýt gần hết tiền, nạp thêm đi"))
    ctx.ask("public_transit.topup_card", "amount")


@template("public_transit", 0.6)
def transit_next_reminder(ctx: Ctx):
    ctx.require("reminders")
    st = transit_state(ctx)
    ctx.install("public_transit", st)
    stop = ctx.rng.choice(sorted({d["stop"] for d in st["departures"]}))
    deps = sorted((d for d in st["departures"] if d["stop"] == stop), key=lambda d: d["time"])
    first = deps[0]
    hh, mm = map(int, first["time"].split(":"))
    dep = at(ctx, ctx.now, hh, mm)
    before = ctx.rng.choice([5, 10])
    remind = dep - timedelta(minutes=before)
    if remind <= ctx.now:
        raise Skip("too soon")
    ctx.say(f"xem chuyến sớm nhất ở trạm {stop} rồi nhắc {ctx.voice.me()} ra trạm trước {say_int(before, ctx.rng)} phút")
    ctx.call("public_transit.next_departures", stop=stop)
    ctx.call("reminders.create", content=f"ra trạm {stop}", time=iso(remind))


# -- parking ------------------------------------------------------------------------------------------------
PLACES = [("Hồ Gươm", ["Bãi xe Hàng Khay", "Bãi đỗ Đinh Tiên Hoàng", "Hầm xe Tràng Tiền Plaza"]),
          ("Vincom Bà Triệu", ["Hầm xe Vincom Bà Triệu", "Bãi xe Lê Văn Hưu"]),
          ("sân bay", ["Bãi đỗ P1 sân bay", "Bãi đỗ ô tô ga quốc nội"]), ("Lotte Center", ["Hầm Lotte Center", "Bãi xe Đào Tấn"]),
          ("chợ Bến Thành", ["Bãi xe Lê Lai", "Hầm xe Saigon Centre"]), ("bệnh viện Bạch Mai", ["Bãi xe Giải Phóng", "Bãi đỗ Phương Mai"]),
          ("phố đi bộ Nguyễn Huệ", ["Hầm xe Nguyễn Huệ", "Bãi xe Tôn Đức Thắng"]), ("Mỹ Đình", ["Bãi đỗ sân vận động Mỹ Đình", "Bãi xe Keangnam"])]


def parking_state(ctx: Ctx, n_active=0):
    places = ctx.rng.sample(PLACES, ctx.rng.randint(2, 4))
    lots = []
    for area, names in places:
        for n in names:
            lots.append({"name": n, "address": f"{ctx.rng.randint(1, 120)} {n.split()[-1]}", "area": area,
                         "price_per_hour": ctx.rng.choice([10000, 15000, 20000, 25000, 30000, 40000]),
                         "available_spots": ctx.rng.choice([0, 3, 8, 15, 40])})
    for i, lot in zip(make_ids(ctx, ["lot", "pk", "p"], len(lots)), lots):
        lot["id"] = i
    sessions = []
    for i in range(n_active):
        lot = ctx.rng.choice(lots)
        start = at(ctx, ctx.now, max(0, ctx.now.hour - ctx.rng.randint(1, 3)))
        hours = ctx.rng.randint(2, 5)
        sessions.append({"id": f"park_{i + 1:02d}", "lot_id": lot["id"], "from_time": iso(start), "hours": hours,
                         "end_time": iso(start + timedelta(hours=hours)), "total": lot["price_per_hour"] * hours, "status": "reserved"})
    return {"lots": lots, "sessions": sessions}, places


@template("parking")
def parking_find(ctx: Ctx):
    st, places = parking_state(ctx)
    ctx.install("parking", st)
    area = ctx.rng.choice(places)[0]
    ctx.say(ctx.pick(f"tìm bãi đỗ xe gần {area}", f"gần {area} có chỗ gửi xe nào không", f"xem bãi đậu xe quanh {area} còn chỗ không"))
    ctx.call("parking.find", near=area)


@template("parking", 1.4)
def parking_reserve(ctx: Ctx):
    st, places = parking_state(ctx)
    for lot in st["lots"]:
        lot["available_spots"] = max(lot["available_spots"], 1)
    ctx.install("parking", st)
    area, names = ctx.rng.choice(places)
    lots = [l for l in st["lots"] if l["area"] == area]
    hours = ctx.rng.choice([1, 2, 2, 3, 4])
    day = ctx.now + timedelta(days=ctx.rng.choice([0, 1]))
    hour = ctx.rng.choice([8, 9, 14, 15, 18, 19])
    start = at(ctx, day, hour)
    if start <= ctx.now:
        start += timedelta(days=1)
    when = f"từ {say_time(hour, 0, ctx.rng)} {say_day(ctx.now, start, ctx.rng)}"
    if ctx.chance(0.5):
        lot = min(lots, key=lambda l: (l["price_per_hour"], st["lots"].index(l)))
        if sum(l["price_per_hour"] == lot["price_per_hour"] for l in lots) > 1:
            raise Skip("tie")
        ctx.say(f"đặt chỗ đỗ xe rẻ nhất gần {area} {when}, {say_int(hours, ctx.rng)} tiếng")
    else:
        lot = ctx.rng.choice(lots)
        ctx.say(ctx.pick(f"đặt chỗ ở {lot['name']} {when} trong {say_int(hours, ctx.rng)} tiếng",
                         f"giữ một chỗ đỗ xe ở {lot['name']} gần {area}, {when}, {say_int(hours, ctx.rng)} tiếng"))
        if f" gần {area}" not in ctx.text:
            area = lot["name"]
    ctx.call("parking.find", near=area)
    ctx.call("parking.reserve", lot_id=lot["id"], from_time=iso(start), hours=hours)


@template("parking", 0.5, "ask")
def parking_reserve_ask(ctx: Ctx):
    st, places = parking_state(ctx)
    ctx.install("parking", st)
    area, _ = ctx.rng.choice(places)
    lot = next(l for l in st["lots"] if l["area"] == area)
    if ctx.chance(0.5):  # one missing value per request: train asks always name exactly one parameter
        hour = ctx.rng.choice([14, 15, 16, 17])
        if at(ctx, ctx.now, hour) <= ctx.now:
            raise Skip("past")
        ctx.say(ctx.pick(f"đặt cho {ctx.voice.me()} một chỗ ở {lot['name']} lúc {say_time(hour, 0, ctx.rng)} nay",
                         f"giữ chỗ đỗ xe ở {lot['name']} từ {say_time(hour, 0, ctx.rng)} hôm nay"))
        missing = "hours"
    else:
        ctx.say(ctx.pick(f"giữ chỗ đỗ xe ở {lot['name']} {say_int(ctx.rng.choice([2, 3]), ctx.rng)} tiếng", f"đặt một chỗ ở {lot['name']} cho {ctx.voice.me()} đỗ hai tiếng"))
        missing = "from_time"
    ctx.call("parking.find", near=lot["name"])
    ctx.ask("parking.reserve", missing)


@template("parking", 0.8)
def parking_end(ctx: Ctx):
    st, _ = parking_state(ctx, n_active=1)
    ctx.install("parking", st)
    ctx.say(ctx.pick("kết thúc phiên đỗ xe hiện tại", "tôi lấy xe rồi, kết thúc gửi xe đi", "dừng phiên gửi xe giúp tôi"))
    ctx.call("parking.list_sessions")
    ctx.call("parking.end_session", session_id=st["sessions"][0]["id"])


@template("parking", 0.4, "ask")
def parking_end_ambiguous(ctx: Ctx):
    st, _ = parking_state(ctx, n_active=2)
    ctx.install("parking", st)
    ctx.say(ctx.pick("kết thúc phiên đỗ xe đi", "tôi lấy xe ra rồi, tắt phiên gửi xe"))
    ctx.call("parking.list_sessions")
    ctx.ask("parking.end_session", "session_id")


# -- train and bus tickets ----------------------------------------------------------------------------------
CITY_PAIRS = [("Hà Nội", "Hải Phòng"), ("Hà Nội", "Đà Nẵng"), ("Hà Nội", "Vinh"), ("Hà Nội", "Lào Cai"), ("Hà Nội", "Huế"),
              ("TP.HCM", "Đà Lạt"), ("TP.HCM", "Nha Trang"), ("TP.HCM", "Vũng Tàu"), ("TP.HCM", "Phan Thiết"), ("Đà Nẵng", "Huế"),
              ("Đà Nẵng", "Quy Nhơn"), ("Hà Nội", "Ninh Bình")]
SAY_CITY = {"TP.HCM": ["Sài Gòn", "thành phố Hồ Chí Minh", "TP.HCM"], "Hà Nội": ["Hà Nội"]}
OPERATORS = {"train": ["Đường sắt Việt Nam SE1", "Đường sắt Việt Nam SE3", "Tàu SE19", "Tàu SP1"],
             "bus": ["Phương Trang", "Hoàng Long", "Thành Bưởi", "Hải Vân", "Kumho Samco"]}


def tickets_state(ctx: Ctx, pair, day, n_bookings=0):
    trips = []
    for kind in ("train", "bus"):
        for _ in range(ctx.rng.randint(1, 3)):
            dep = ctx.rng.choice([6, 7, 8, 9, 13, 14, 19, 21, 22])
            dur = ctx.rng.choice([2, 3, 6, 8, 12])
            trips.append({"type": kind, "operator": ctx.rng.choice(OPERATORS[kind]), "origin": pair[0], "destination": pair[1],
                          "date": day.strftime("%Y-%m-%d"), "depart": f"{dep:02d}:{ctx.pick('00', '30')}",
                          "arrive": f"{(dep + dur) % 24:02d}:{ctx.pick('00', '15', '45')}",
                          "price": ctx.rng.choice([150000, 220000, 280000, 350000, 450000, 690000, 920000]),
                          "seats_left": ctx.rng.choice([2, 5, 12, 30])})
    other = ctx.rng.choice([p for p in CITY_PAIRS if p != pair])
    trips.append({"type": "bus", "operator": ctx.rng.choice(OPERATORS["bus"]), "origin": other[0], "destination": other[1],
                  "date": day.strftime("%Y-%m-%d"), "depart": "07:00", "arrive": "12:00", "price": 250000, "seats_left": 9})
    ctx.rng.shuffle(trips)
    for i, t in zip(make_ids(ctx, ["trip", "tr", "t"], len(trips)), trips):
        t["id"] = i
    bookings = []
    for k in range(n_bookings):
        t = ctx.rng.choice([t for t in trips if (t["origin"], t["destination"]) == pair])
        bookings.append({"id": f"tk_{k + 1:02d}", "trip_id": t["id"], "seats": 1, "total": t["price"], "status": "confirmed"})
    return {"trips": trips, "bookings": bookings}


def _city(ctx: Ctx, c: str) -> str:
    return ctx.rng.choice(SAY_CITY.get(c, [c]))


@template("train_bus_tickets")
def tickets_search(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 5, 6]))
    ctx.install("train_bus_tickets", tickets_state(ctx, pair, day))
    kind = ctx.pick("train", "bus", None)
    word = {"train": "vé tàu", "bus": "vé xe khách", None: "vé tàu xe"}[kind]
    ctx.say(ctx.pick(f"tìm {word} từ {_city(ctx, pair[0])} đi {_city(ctx, pair[1])} {say_day(ctx.now, day, ctx.rng)}",
                     f"{say_day(ctx.now, day, ctx.rng)} có {'chuyến tàu' if kind == 'train' else 'chuyến xe'} nào {_city(ctx, pair[0])} đi {_city(ctx, pair[1])} không"))
    if kind is None and "chuyến xe" in ctx.text:
        kind = "bus"
    ctx.call("train_bus_tickets.search", origin=pair[0], destination=pair[1], date=day.strftime("%Y-%m-%d"), type=kind)


@template("train_bus_tickets", 1.5)
def tickets_book(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 5, 6]))
    st = tickets_state(ctx, pair, day)
    ctx.install("train_bus_tickets", st)
    kind = ctx.pick("train", "bus")
    trips = [t for t in st["trips"] if (t["origin"], t["destination"]) == pair and t["type"] == kind]
    if not trips:
        raise Skip("no trip")
    seats = ctx.rng.choice([1, 1, 2, 2, 3, 4])
    how = ctx.pick("earliest", "cheapest", "time")
    if how == "earliest":
        trip = min(trips, key=lambda t: t["depart"])
        pref = "chuyến sớm nhất"
    elif how == "cheapest":
        trip = min(trips, key=lambda t: t["price"])
        pref = "chuyến rẻ nhất"
    else:
        trip = ctx.rng.choice(trips)
        hh, mm = map(int, trip["depart"].split(":"))
        pref = f"chuyến {say_time(hh, mm, ctx.rng)}"
    if sum(1 for t in trips if (t["depart"] if how != "cheapest" else t["price"]) == (trip["depart"] if how != "cheapest" else trip["price"])) > 1:
        raise Skip("tie")
    if seats > trip["seats_left"]:
        raise Skip("not enough seats")
    word = "vé tàu" if kind == "train" else "vé xe khách"
    ctx.say(ctx.pick(f"đặt {say_int(seats, ctx.rng, 0.8)} {word} {_city(ctx, pair[0])} đi {_city(ctx, pair[1])} {say_day(ctx.now, day, ctx.rng)}, {pref}",
                     f"{say_day(ctx.now, day, ctx.rng)} {ctx.voice.me()} đi {_city(ctx, pair[1])} từ {_city(ctx, pair[0])}, đặt {say_int(seats, ctx.rng, 0.8)} {word} {pref}"))
    ctx.call("train_bus_tickets.search", origin=pair[0], destination=pair[1], date=day.strftime("%Y-%m-%d"), type=kind)
    ctx.call("train_bus_tickets.book", trip_id=trip["id"], seats=seats)


@template("train_bus_tickets", 0.6)
def tickets_bookings(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    ctx.install("train_bus_tickets", tickets_state(ctx, pair, ctx.now + timedelta(days=3), n_bookings=ctx.rng.randint(1, 2)))
    ctx.say(ctx.pick("tôi đã đặt những vé tàu xe nào", "xem lại vé xe khách đã đặt", "kiểm tra vé tàu của tôi"))
    ctx.call("train_bus_tickets.my_bookings")


@template("train_bus_tickets", 0.8)
def tickets_cancel(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    st = tickets_state(ctx, pair, ctx.now + timedelta(days=3), n_bookings=1)
    ctx.install("train_bus_tickets", st)
    ctx.say(ctx.pick(f"huỷ vé đi {_city(ctx, pair[1])} giúp tôi", f"{ctx.voice.me()} không đi {_city(ctx, pair[1])} nữa, huỷ vé đi",
                     f"huỷ cái vé {_city(ctx, pair[0])} đi {_city(ctx, pair[1])} đã đặt"))
    ctx.call("train_bus_tickets.my_bookings")
    ctx.call("train_bus_tickets.cancel", booking_id=st["bookings"][0]["id"])


@template("train_bus_tickets", 0.6, "ask")
def tickets_ask_date(ctx: Ctx):
    pair = ctx.rng.choice(CITY_PAIRS)
    ctx.install("train_bus_tickets", tickets_state(ctx, pair, ctx.now + timedelta(days=3)))
    ctx.say(ctx.pick(f"đặt vé tàu từ {_city(ctx, pair[0])} đi {_city(ctx, pair[1])}", f"tìm vé xe khách {_city(ctx, pair[0])} - {_city(ctx, pair[1])}",
                     f"sắp tới {ctx.voice.me()} đi {_city(ctx, pair[1])}, đặt giúp vé tàu từ {_city(ctx, pair[0])}"))
    ctx.ask("train_bus_tickets.search", "date")


@template("train_bus_tickets", 0.8)
def tickets_book_calendar(ctx: Ctx):
    ctx.require("calendar")
    pair = ctx.rng.choice(CITY_PAIRS)
    day = ctx.now + timedelta(days=ctx.rng.choice([1, 2, 3, 4]))
    st = tickets_state(ctx, pair, day)
    ctx.install("train_bus_tickets", st)
    trips = [t for t in st["trips"] if (t["origin"], t["destination"]) == pair and t["type"] == "train"]
    if not trips:
        raise Skip("no train")
    trip = min(trips, key=lambda t: t["depart"])
    if sum(t["depart"] == trip["depart"] for t in trips) > 1:
        raise Skip("tie")
    hh, mm = map(int, trip["depart"].split(":"))
    start = at(ctx, day, hh, mm)
    title = f"Tàu đi {pair[1]}"
    ctx.say(f"đặt một vé tàu sớm nhất {_city(ctx, pair[0])} đi {_city(ctx, pair[1])} {say_day(ctx.now, day, ctx.rng)} rồi thêm vào lịch, tên là {title.lower()}")
    ctx.call("train_bus_tickets.search", origin=pair[0], destination=pair[1], date=day.strftime("%Y-%m-%d"), type="train")
    ctx.call("train_bus_tickets.book", trip_id=trip["id"], seats=1)
    ctx.call("calendar.create_event", title=title, start=iso(start))


# -- ecommerce ----------------------------------------------------------------------------------------------
PRODUCTS = [("Tai nghe bluetooth Soundpeats Air4", "tai nghe", 690000, "Soundpeats Official", ["tai nghe bluetooth", "tai nghe"]),
            ("Tai nghe chụp tai Sony WH-CH520", "tai nghe", 1290000, "Sony Store", ["tai nghe chụp tai", "tai nghe Sony"]),
            ("Sạc dự phòng Anker 10000mAh", "phụ kiện", 450000, "Anker VN", ["sạc dự phòng", "pin dự phòng"]),
            ("Ốp lưng iPhone 15 trong suốt", "phụ kiện", 89000, "Phụ kiện Mall", ["ốp lưng iPhone", "ốp điện thoại"]),
            ("Nồi chiên không dầu Lock&Lock 5.2L", "gia dụng", 1590000, "LocknLock", ["nồi chiên không dầu", "nồi chiên"]),
            ("Bình giữ nhiệt Lock&Lock 500ml", "gia dụng", 320000, "LocknLock", ["bình giữ nhiệt"]),
            ("Bàn phím cơ Akko 3068", "máy tính", 1450000, "Akko VN", ["bàn phím cơ", "bàn phím"]),
            ("Chuột không dây Logitech M331", "máy tính", 390000, "Logitech", ["chuột không dây", "chuột máy tính"]),
            ("Áo thun nam cotton basic", "thời trang", 159000, "Coolmate", ["áo thun nam", "áo thun"]),
            ("Giày chạy bộ Biti's Hunter", "thời trang", 899000, "Biti's", ["giày chạy bộ", "giày Biti's"]),
            ("Kem chống nắng La Roche-Posay 50ml", "làm đẹp", 520000, "Hasaki", ["kem chống nắng"]),
            ("Sách Nhà giả kim", "sách", 79000, "Fahasa", ["sách Nhà giả kim", "Nhà giả kim"]),
            ("Quạt điện mini để bàn", "gia dụng", 180000, "Điện máy Xanh", ["quạt mini", "quạt để bàn"]),
            ("Balo laptop chống nước 15.6 inch", "túi ví", 420000, "Mikkor", ["balo laptop", "balo"])]


def ecommerce_state(ctx: Ctx, orders=()):
    """(state, spoken names of the orders)."""
    picks = ctx.rng.sample(PRODUCTS, ctx.rng.randint(8, 13))
    ids = make_ids(ctx, ["p", "prd", "item", "sp"], len(picks))
    products = [{"id": i, "name": n, "price": pr, "seller": s, "category": c, "rating": round(ctx.rng.uniform(4.0, 4.9), 1),
                 "in_stock": True} for i, (n, c, pr, s, _) in zip(ids, picks)]
    out = []
    for k, status in enumerate(orders):
        prod = ctx.rng.choice([p for p in PRODUCTS if p[0] not in {o["items"][0]["name"] for o in out}])
        placed = ctx.now - timedelta(days=ctx.rng.randint(1, 9))
        o = {"id": f"ord_{k + 1:02d}", "items": [{"product_id": f"x{k}", "name": prod[0], "price": prod[2], "quantity": 1}],
             "spoken": prod[4][0],
             "total": prod[2], "status": status, "placed_at": iso(placed)}
        if status == "delivered":
            o["delivered_at"] = iso(placed + timedelta(days=2))
        out.append(o)
    spoken = [o.pop("spoken") for o in out]
    return {"products": products, "cart": [], "orders": out, "returns": []}, spoken


def _product(ctx: Ctx, st, unique=True):
    names = {p["name"]: p for p in st["products"]}
    options = []
    for n, c, pr, s, spoken in PRODUCTS:
        if n in names:
            for q in spoken:
                hits = [p for p in st["products"] if fold(q) in fold(p["name"] + " " + p["category"] + " " + p["seller"])]
                if (len(hits) == 1) == unique:
                    options.append((names[n], q))
    if not options:
        raise Skip("no product")
    return ctx.rng.choice(options)


@template("ecommerce")
def shop_search(ctx: Ctx):
    st, _ = ecommerce_state(ctx)
    ctx.install("ecommerce", st)
    p, q = _product(ctx, st)
    if ctx.chance(0.45):
        cap = ((p["price"] * 13 // 10) // 50000 + 1) * 50000
        ctx.say(ctx.pick(f"tìm {q} giá dưới {say_money(cap, ctx.rng)} trên sàn", f"có {q} nào dưới {say_money(cap, ctx.rng)} không"))
        ctx.call("ecommerce.search", query=q, max_price=cap)
    else:
        ctx.say(ctx.pick(f"tìm {q} trên app mua sắm", f"xem trên sàn có bán {q} không", f"tìm giúp {ctx.voice.me()} {q} online"))
        ctx.call("ecommerce.search", query=q)


@template("ecommerce", 1.4)
def shop_buy(ctx: Ctx):
    st, _ = ecommerce_state(ctx)
    ctx.install("ecommerce", st)
    p, q = _product(ctx, st)
    qty = ctx.rng.choice([1, 1, 1, 2])
    pay = ctx.pick(None, None, "ewallet", "bank", "cod")
    pay_said = {None: "", "ewallet": ", trả bằng ví điện tử", "bank": ", thanh toán qua ngân hàng", "cod": ", thanh toán khi nhận hàng"}[pay]
    if ctx.chance(0.5):
        ctx.say(f"đặt mua {say_int(qty, ctx.rng, 0.8)} cái {q} trên sàn{pay_said}")
    else:
        qty = 1
        ctx.say(ctx.pick(f"mua {q} online {ctx.voice.please()}{pay_said}", f"tìm {q} rồi đặt hàng luôn{pay_said}"))
    r = ctx.call("ecommerce.search", query=q)
    ctx.call("ecommerce.add_to_cart", product_id=r["products"][0]["id"], quantity=qty)
    ctx.call("ecommerce.checkout", payment=pay)


@template("ecommerce", 0.8)
def shop_orders(ctx: Ctx):
    ctx.install("ecommerce", ecommerce_state(ctx, orders=ctx.rng.sample(["placed", "shipping", "delivered"], 2))[0])
    ctx.say(ctx.pick("đơn hàng online của tôi giao tới đâu rồi", "kiểm tra mấy đơn mua trên sàn", "xem trạng thái đơn hàng gần đây"))
    ctx.call("ecommerce.order_status")


@template("ecommerce", 0.8)
def shop_cancel(ctx: Ctx):
    st, spoken = ecommerce_state(ctx, orders=[ctx.pick("placed", "shipping"), "delivered"])
    ctx.install("ecommerce", st)
    o, name = st["orders"][0], spoken[0]
    ctx.say(ctx.pick(f"huỷ đơn {name} đã đặt", f"{ctx.voice.me()} không lấy {name} nữa, huỷ đơn đó đi", f"huỷ giúp cái đơn {name}"))
    ctx.call("ecommerce.order_status")
    ctx.call("ecommerce.cancel_order", order_id=o["id"])


@template("ecommerce", 0.8)
def shop_return(ctx: Ctx):
    st, spoken = ecommerce_state(ctx, orders=["delivered", ctx.pick("placed", "shipping")])
    ctx.install("ecommerce", st)
    o, name = st["orders"][0], spoken[0]
    reason, said = ctx.rng.choice([("wrong_item", "giao sai hàng"), ("damaged", "hàng bị vỡ"), ("damaged", "hàng bị hỏng"),
                                   ("changed_mind", "không cần nữa"), ("wrong_item", "giao nhầm màu")])
    ctx.say(ctx.pick(f"trả lại {name} vì {said}", f"{name} {said}, làm yêu cầu trả hàng giúp {ctx.voice.me()}",
                     f"tạo yêu cầu hoàn tiền cho đơn {name}, {said}"))
    ctx.call("ecommerce.order_status")
    ctx.call("ecommerce.request_return", order_id=o["id"], reason=reason)


@template("ecommerce", 0.4, "ask")
def shop_return_ask(ctx: Ctx):
    st, spoken = ecommerce_state(ctx, orders=["delivered"])
    ctx.install("ecommerce", st)
    name = spoken[0]
    ctx.say(ctx.pick(f"trả lại đơn {name} giúp {ctx.voice.me()}", f"làm thủ tục trả hàng cái {name}"))
    ctx.call("ecommerce.order_status")
    ctx.ask("ecommerce.request_return", "reason")


# -- event tickets ------------------------------------------------------------------------------------------
EVENTS = [("Liveshow Mỹ Tâm Tri Âm", "ca nhạc", "Sân vận động Mỹ Đình", 1500000), ("Concert Hà Anh Tuấn", "ca nhạc", "Nhà hát Hòa Bình", 1200000),
          ("Đen Vâu Show", "ca nhạc", "Cung Điền kinh Mỹ Đình", 900000), ("Kịch Bỉ vỏ", "kịch", "Sân khấu Idecaf", 350000),
          ("Kịch Lá sầu riêng", "kịch", "Nhà hát Tuổi trẻ", 300000), ("Hà Nội FC gặp Công An Hà Nội", "bóng đá", "Sân Hàng Đẫy", 150000),
          ("Triển lãm tranh Đông Hồ", "triển lãm", "Bảo tàng Mỹ thuật", 50000), ("Phim Lật mặt 8", "phim", "CGV Vincom", 110000),
          ("Hòa nhạc giao hưởng mùa thu", "hòa nhạc", "Nhà hát Lớn", 800000), ("Lễ hội ẩm thực đường phố", "lễ hội", "Công viên Thống Nhất", 0),
          ("Stand-up comedy Saigon Tếu", "hài", "Saigon Tếu Club", 250000), ("Xiếc Làng tôi", "xiếc", "Nhà hát Lớn", 600000)]


def events_state(ctx: Ctx):
    picks = ctx.rng.sample(EVENTS, ctx.rng.randint(5, 9))
    ids = make_ids(ctx, ["ev", "evt", "e"], len(picks))
    events = []
    for i, (n, c, v, p) in zip(ids, picks):
        day = ctx.now + timedelta(days=ctx.rng.randint(1, 12))
        events.append({"id": i, "name": n, "category": c, "date": day.strftime("%Y-%m-%d"), "time": ctx.pick("19:30", "20:00", "15:00", "09:00"),
                       "venue": v, "price": p, "available": ctx.rng.choice([4, 10, 50, 200])})
    return {"events": events, "bookings": []}


@template("event_tickets")
def events_search(ctx: Ctx):
    st = events_state(ctx)
    ctx.install("event_tickets", st)
    e = ctx.rng.choice(st["events"])
    if ctx.chance(0.5):
        ctx.say(ctx.pick(f"sắp tới có sự kiện {e['category']} nào không", f"tìm vé {e['category']} gần đây", f"có show {e['category']} nào hay không"))
        ctx.call("event_tickets.search", query=e["category"])
    elif ctx.chance(0.3):
        ctx.say(ctx.pick("có sự kiện gì sắp diễn ra không", "liệt kê các sự kiện đang bán vé"))
        ctx.call("event_tickets.search")
    else:
        ctx.say(ctx.pick(f"tìm vé {e['name']}", f"{e['name']} còn vé không", f"xem lịch diễn {e['name']}"))
        ctx.call("event_tickets.search", query=e["name"])


@template("event_tickets", 1.4)
def events_book(ctx: Ctx):
    st = events_state(ctx)
    ctx.install("event_tickets", st)
    e = ctx.rng.choice(st["events"])
    qty = ctx.rng.choice([1, 2, 2, 3, 4])
    if qty > e["available"]:
        raise Skip("sold out")
    ctx.say(ctx.pick(f"đặt {say_int(qty, ctx.rng, 0.8)} vé {e['name']}", f"mua {say_int(qty, ctx.rng, 0.8)} vé xem {e['name']} giúp {ctx.voice.me()}",
                     f"giữ {say_int(qty, ctx.rng, 0.8)} vé {e['name']} ở {e['venue']}"))
    r = ctx.call("event_tickets.search", query=e["name"])
    ctx.call("event_tickets.book", event_id=r["events"][0]["id"], quantity=qty)


@template("event_tickets", 0.5, "ask")
def events_book_ask(ctx: Ctx):
    st = events_state(ctx)
    ctx.install("event_tickets", st)
    e = ctx.rng.choice(st["events"])
    ctx.say(ctx.pick(f"đặt vé {e['name']}", f"mua vé xem {e['name']} đi"))
    ctx.call("event_tickets.search", query=e["name"])
    ctx.ask("event_tickets.book", "quantity")


@template("event_tickets", 0.8)
def events_book_and_tell(ctx: Ctx):
    st = events_state(ctx)
    ctx.install("event_tickets", st)
    who, send, verb = messenger(ctx)
    e = ctx.rng.choice(st["events"])
    if e["available"] < 2:
        raise Skip("sold out")
    ctx.say(f"đặt hai vé {e['name']} rồi {verb} {who} là đã có vé")
    r = ctx.call("event_tickets.search", query=e["name"])
    ctx.call("event_tickets.book", event_id=r["events"][0]["id"], quantity=2)
    send(f"Đã có vé {e['name']} rồi nhé")


# -- habit tracker ------------------------------------------------------------------------------------------
HABITS = [("Uống đủ 2 lít nước", ["uống nước", "uống đủ nước"]), ("Chạy bộ", ["chạy bộ"]), ("Đọc sách 30 phút", ["đọc sách"]),
          ("Thiền", ["thiền", "ngồi thiền"]), ("Học tiếng Anh", ["học tiếng Anh"]), ("Ngủ trước 11 giờ", ["ngủ sớm"]),
          ("Tập yoga", ["tập yoga", "yoga"]), ("Không ăn đồ ngọt", ["không ăn đồ ngọt", "nhịn đồ ngọt"])]


def habits_state(ctx: Ctx):
    picks = ctx.rng.sample(HABITS, ctx.rng.randint(3, 6))
    ids = make_ids(ctx, ["hb", "habit", "h"], len(picks))
    habits = []
    for i, (n, _) in zip(ids, picks):
        last = ctx.now - timedelta(days=ctx.rng.choice([1, 1, 2, 5]))
        habits.append({"id": i, "name": n, "streak": ctx.rng.randint(0, 30), "last_logged": last.strftime("%Y-%m-%d")})
    return {"habits": habits, "logs": []}, picks


@template("habit_tracker", 1.4)
def habit_log(ctx: Ctx):
    st, picks = habits_state(ctx)
    ctx.install("habit_tracker", st)
    k = ctx.rng.randrange(len(picks))
    h, said = st["habits"][k], ctx.rng.choice(picks[k][1])
    day = ctx.now
    ctx.say(ctx.pick(f"hôm nay {ctx.voice.me()} {said} rồi, đánh dấu giúp", f"ghi nhận thói quen {said} hôm nay",
                     f"tích {said} cho hôm nay", f"đánh dấu đã {said} hôm nay"))
    ctx.call("habit_tracker.list_habits")
    ctx.call("habit_tracker.log", habit_id=h["id"], date=day.strftime("%Y-%m-%d"))


@template("habit_tracker", 0.5)
def habit_log_yesterday(ctx: Ctx):
    st, picks = habits_state(ctx)
    for h in st["habits"]:
        h["last_logged"] = (ctx.now - timedelta(days=2)).strftime("%Y-%m-%d")
    ctx.install("habit_tracker", st)
    k = ctx.rng.randrange(len(picks))
    ctx.say(ctx.pick(f"hôm qua {ctx.voice.me()} quên ghi, hôm qua có {ctx.rng.choice(picks[k][1])} rồi nha",
                     f"đánh dấu {ctx.rng.choice(picks[k][1])} cho ngày hôm qua"))
    ctx.call("habit_tracker.list_habits")
    ctx.call("habit_tracker.log", habit_id=st["habits"][k]["id"], date=(ctx.now - timedelta(days=1)).strftime("%Y-%m-%d"))


@template("habit_tracker", 0.6)
def habit_streak(ctx: Ctx):
    st, picks = habits_state(ctx)
    ctx.install("habit_tracker", st)
    k = ctx.rng.randrange(len(picks))
    ctx.say(ctx.pick(f"chuỗi {ctx.rng.choice(picks[k][1])} của {ctx.voice.me()} được bao nhiêu ngày rồi", "xem các thói quen và chuỗi ngày liên tiếp",
                     "dạo này tôi giữ thói quen thế nào"))
    ctx.call("habit_tracker.list_habits")


@template("habit_tracker", 0.6)
def habit_log_two(ctx: Ctx):
    st, picks = habits_state(ctx)
    ctx.install("habit_tracker", st)
    a, b = ctx.rng.sample(range(len(picks)), 2)
    ctx.say(f"hôm nay {ctx.voice.me()} {ctx.rng.choice(picks[a][1])} với {ctx.rng.choice(picks[b][1])} rồi, ghi lại hai cái đó")
    ctx.call("habit_tracker.list_habits")
    for k in (a, b):
        ctx.call("habit_tracker.log", habit_id=st["habits"][k]["id"], date=ctx.now.strftime("%Y-%m-%d"))


# -- pantry -------------------------------------------------------------------------------------------------
PANTRY = [("Trứng gà", "quả", ["trứng", "trứng gà"]), ("Gạo", "kg", ["gạo"]), ("Sữa tươi", "hộp", ["sữa", "sữa tươi"]),
          ("Mì gói", "gói", ["mì gói", "mì tôm"]), ("Nước mắm", "chai", ["nước mắm"]), ("Khoai tây", "củ", ["khoai tây"]),
          ("Hành tây", "củ", ["hành tây"]), ("Cà chua", "quả", ["cà chua"]), ("Đường", "gói", ["đường"]), ("Bột mì", "gói", ["bột mì"])]


def pantry_state(ctx: Ctx):
    picks = ctx.rng.sample(PANTRY, ctx.rng.randint(4, 8))
    ids = make_ids(ctx, ["it", "item", "pt"], len(picks))
    items = [{"id": i, "name": n, "stock": ctx.rng.choice([0, 1, 2, 3, 5, 8, 10, 12]), "unit": u} for i, (n, u, _) in zip(ids, picks)]
    return {"items": items}, picks


@template("pantry")
def pantry_list(ctx: Ctx):
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    k = ctx.rng.randrange(len(picks))
    ctx.say(ctx.pick(f"tủ bếp còn bao nhiêu {ctx.rng.choice(picks[k][2])}", "trong bếp còn những gì", f"nhà còn {ctx.rng.choice(picks[k][2])} không"))
    ctx.call("pantry.list_items")


@template("pantry", 1.3)
def pantry_consume(ctx: Ctx):
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    options = [k for k, it in enumerate(st["items"]) if it["stock"] >= 2]
    if not options:
        raise Skip("empty pantry")
    k = ctx.rng.choice(options)
    it = st["items"][k]
    qty = ctx.rng.randint(1, min(4, it["stock"]))
    ctx.say(ctx.pick(f"vừa dùng {say_int(qty, ctx.rng, 0.8)} {it['unit']} {ctx.rng.choice(picks[k][2])}, trừ trong tủ bếp đi",
                     f"ghi là đã lấy {say_int(qty, ctx.rng, 0.8)} {it['unit']} {ctx.rng.choice(picks[k][2])} trong bếp"))
    ctx.call("pantry.list_items")
    ctx.call("pantry.consume", item_id=it["id"], quantity=qty)


@template("pantry", 0.9)
def pantry_restock(ctx: Ctx):
    ctx.require("shopping_list")
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    k = ctx.rng.randrange(len(picks))
    it, said = st["items"][k], ctx.rng.choice(picks[k][2])
    ctx.say(ctx.pick(f"xem trong bếp còn {said} không, hết thì thêm vào danh sách đi chợ",
                     f"nếu tủ bếp hết {said} thì ghi vào danh sách mua sắm, còn thì thôi"))
    ctx.call("pantry.list_items")
    if it["stock"] == 0:
        ctx.call("shopping_list.add", name=said)


@template("pantry", 0.4, "ask")
def pantry_consume_ask(ctx: Ctx):
    st, picks = pantry_state(ctx)
    ctx.install("pantry", st)
    k = ctx.rng.randrange(len(picks))
    ctx.say(ctx.pick(f"trừ {ctx.rng.choice(picks[k][2])} trong tủ bếp giúp {ctx.voice.me()}", f"ghi là vừa dùng {ctx.rng.choice(picks[k][2])}"))
    ctx.call("pantry.list_items")
    ctx.ask("pantry.consume", "quantity")


@template("ecommerce", 0.3)
def contact_gift(ctx: Ctx):
    """Buy a gift and tell someone (two apps)."""
    st, _ = ecommerce_state(ctx)
    ctx.install("ecommerce", st)
    p, q = _product(ctx, st)
    who, send, verb = messenger(ctx)
    ctx.say(f"đặt mua {q} trên sàn rồi {verb} {who} là quà đang trên đường giao")
    r = ctx.call("ecommerce.search", query=q)
    ctx.call("ecommerce.add_to_cart", product_id=r["products"][0]["id"], quantity=1)
    ctx.call("ecommerce.checkout")
    send("Quà đang trên đường giao nhé")


__all__ = ["contact", "spoken_name"]
