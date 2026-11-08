"""Catalog entries of the round-4 invented apps (lifemate/synth/invented), written like the organisers' catalog.

Round 4 adds apps in five interaction families (booking at a place, devices read before they are set, orders and services
with a status, accounts and money, content and records). V4_HELDOUT apps are never trained: they make the gate and the
evaluation set of round 4 (notebook 06), so a gain there is generalisation to apps the model has not seen. No app here is a
near copy of the four apps held out of train (bike_rental, robot_vacuum, video_meeting, package_tracking); ev_charging is the
closest one, which is why it is held out.
"""
from __future__ import annotations

from pathlib import Path

from .invented_catalog import (
    INVENTED_DIR,
    _app,
    _bool,
    _date,
    _dt,
    _enum,
    _id,
    _int,
    _money,
    _range,
    _text,
    _tool,
)

V4_HELDOUT = ["ev_charging", "swimming_pool", "water_purifier", "aquarium", "birthday_cake", "savings_goals", "apartment",
              "school_bus"]


def _times(desc):
    return {"type": "array", "items": {"type": "string"}, "description": desc}


def heldout_apps() -> list[dict]:
    apps = []
    a = "ev_charging"
    apps.append(_app(a, "Trạm sạc xe điện", "mobility", "Tìm trụ sạc còn trống, giữ chỗ và bắt đầu sạc xe điện", [
        _tool(a, "find_chargers", "read", "Trụ sạc tại các trạm, lọc theo trạm/khu vực và loại cổng sạc",
              {"near": _text("Tên trạm hoặc khu vực, ví dụ Vincom Thảo Điền", fuzzy=True),
               "connector": _enum(["CCS2", "Type 2", "CHAdeMO"], "Loại cổng sạc")}, [], "chargers[]"),
        _tool(a, "reserve", "write", "Giữ chỗ một trụ sạc còn trống",
              {"charger_id": _id("ID trụ sạc, lấy từ ev_charging.find_chargers", "ev_charging.chargers"), "start": _dt()},
              ["charger_id", "start"], "session"),
        _tool(a, "start_charging", "write", "Bắt đầu sạc tại một trụ (trụ trống hoặc trụ đã giữ chỗ)",
              {"charger_id": _id("ID trụ sạc, lấy từ ev_charging.find_chargers", "ev_charging.chargers"),
               "target_percent": _range(1, 100, "Sạc tới bao nhiêu phần trăm pin, mặc định 100")}, ["charger_id"], "session"),
        _tool(a, "my_sessions", "read", "Các lượt giữ chỗ và lượt sạc", returns="sessions[]"),
        _tool(a, "cancel", "write", "Huỷ một lượt giữ chỗ",
              {"session_id": _id("ID lượt giữ chỗ, lấy từ ev_charging.my_sessions", "ev_charging.sessions")}, ["session_id"]),
    ]))
    a = "swimming_pool"
    apps.append(_app(a, "Đặt ca bơi", "sports", "Xem ca bơi, lớp bơi ở các hồ bơi, đặt chỗ và huỷ", [
        _tool(a, "list_sessions", "read", "Ca bơi và lớp bơi, lọc theo hồ bơi, ngày và loại",
              {"pool": _text("Tên hồ bơi hoặc khu vực, ví dụ hồ bơi Yết Kiêu", fuzzy=True), "date": _date(),
               "kind": _enum(["free_swim", "adult_class", "kids_class"], "Loại ca: bơi tự do, lớp người lớn, lớp trẻ em")},
              [], "sessions[]"),
        _tool(a, "book", "write", "Đặt chỗ một ca bơi",
              {"session_id": _id("ID ca bơi, lấy từ swimming_pool.list_sessions", "swimming_pool.sessions"),
               "people": _int("Số người, số nguyên, mặc định 1")}, ["session_id"], "booking"),
        _tool(a, "my_bookings", "read", "Các ca bơi đã đặt", returns="bookings[]"),
        _tool(a, "cancel_booking", "write", "Huỷ ca bơi đã đặt",
              {"booking_id": _id("ID lượt đặt, lấy từ swimming_pool.my_bookings", "swimming_pool.bookings")}, ["booking_id"]),
        _tool(a, "get_membership", "read", "Thẻ bơi: số buổi còn lại và hạn dùng", returns="membership"),
    ]))
    a = "water_purifier"
    apps.append(_app(a, "Máy lọc nước", "home", "Chế độ nước nóng/lạnh, khoá trẻ em và thay lõi lọc của máy lọc nước", [
        _tool(a, "get_status", "read", "Các máy lọc nước: chế độ, nhiệt độ nước nóng, khoá trẻ em, tuổi thọ từng lõi lọc",
              returns="devices[]"),
        _tool(a, "set_mode", "write", "Đổi chế độ máy và nhiệt độ nước nóng",
              {"device_id": _id("ID máy, lấy từ water_purifier.get_status", "water_purifier.devices"),
               "mode": _enum(["normal", "hot", "cold", "eco"]),
               "hot_temp": _range(40, 95, "Nhiệt độ nước nóng, độ C, chỉ ở chế độ hot")}, ["device_id"], "device"),
        _tool(a, "set_child_lock", "write", "Bật/tắt khoá trẻ em của vòi nóng",
              {"device_id": _id("ID máy, lấy từ water_purifier.get_status", "water_purifier.devices"), "enabled": _bool()},
              ["device_id", "enabled"], "device"),
        _tool(a, "request_filter_change", "write", "Hẹn thợ thay lõi lọc",
              {"device_id": _id("ID máy, lấy từ water_purifier.get_status", "water_purifier.devices"),
               "filters": _times("Tên lõi lọc, lấy từ filters của water_purifier.get_status, ví dụ [\"lõi PP\"]; bỏ trống để thay "
                                 "mọi lõi dưới 20%"),
               "date": _date()}, ["device_id", "date"], "request"),
    ]))
    a = "aquarium"
    apps.append(_app(a, "Bể cá thông minh", "home", "Đèn, nhiệt độ nước và máy cho cá ăn tự động của bể cá", [
        _tool(a, "get_status", "read", "Các bể cá: nhiệt độ hiện tại và cài đặt, đèn, máy cho ăn (số phần còn lại, giờ cho ăn)",
              returns="tanks[]"),
        _tool(a, "set_light", "write", "Bật/tắt đèn bể",
              {"tank_id": _id("ID bể cá, lấy từ aquarium.get_status", "aquarium.tanks"), "power": _enum(["on", "off"])},
              ["tank_id", "power"], "tank"),
        _tool(a, "set_temperature", "write", "Đặt nhiệt độ nước của bể",
              {"tank_id": _id("ID bể cá, lấy từ aquarium.get_status", "aquarium.tanks"),
               "target_temp": _range(20, 32, "Nhiệt độ nước, độ C, số nguyên, ví dụ 26")}, ["tank_id", "target_temp"], "tank"),
        _tool(a, "feed_now", "write", "Cho cá ăn ngay",
              {"tank_id": _id("ID bể cá, lấy từ aquarium.get_status", "aquarium.tanks"),
               "portions": _int("Số phần thức ăn, mặc định 1")}, ["tank_id"], "tank"),
        _tool(a, "set_feeding_times", "write", "Đặt các giờ cho ăn tự động trong ngày (thay toàn bộ lịch cũ)",
              {"tank_id": _id("ID bể cá, lấy từ aquarium.get_status", "aquarium.tanks"),
               "times": _times("Giờ cho ăn dạng HH:MM, ví dụ [\"07:00\", \"18:30\"]")}, ["tank_id", "times"], "tank"),
    ]))
    a = "birthday_cake"
    apps.append(_app(a, "Đặt bánh kem", "food", "Tìm bánh kem, đặt bánh có ghi chữ, đổi giờ nhận và huỷ đơn", [
        _tool(a, "search_cakes", "read", "Tìm bánh theo tên, tiệm hoặc vị, lọc theo cỡ",
              {"query": _text("Tên bánh, tên tiệm hoặc vị, ví dụ bánh kem dâu", fuzzy=True),
               "size_cm": _int("Đường kính bánh, cm, ví dụ 20")}, [], "cakes[]"),
        _tool(a, "place_order", "write", "Đặt bánh",
              {"cake_id": _id("ID bánh, lấy từ birthday_cake.search_cakes", "birthday_cake.cakes"),
               "time": {"type": "string", "description": "Giờ nhận bánh, ISO-8601 đầy đủ giây và offset múi giờ, ví dụ "
                                                         "2026-11-11T05:30:00+07:00", "format": "date-time"},
               "delivery": _enum(["pickup", "delivery"], "Tự đến lấy hay giao tận nơi"),
               "message": _text("Chữ ghi trên bánh, giữ nguyên như người dùng nói", fuzzy=True),
               "address": _text("Địa chỉ giao, chỉ khi giao tận nơi", fuzzy=True)}, ["cake_id", "time", "delivery"], "order"),
        _tool(a, "my_orders", "read", "Các đơn bánh đã đặt", returns="orders[]"),
        _tool(a, "change_time", "write", "Đổi giờ nhận bánh",
              {"order_id": _id("ID đơn, lấy từ birthday_cake.my_orders", "birthday_cake.orders"),
               "time": {"type": "string", "description": "Giờ nhận mới, ISO-8601 đầy đủ giây và offset múi giờ, ví dụ "
                                                         "2026-11-11T05:30:00+07:00", "format": "date-time"}},
              ["order_id", "time"], "order"),
        _tool(a, "cancel_order", "write", "Huỷ đơn bánh (chỉ khi tiệm chưa làm)",
              {"order_id": _id("ID đơn, lấy từ birthday_cake.my_orders", "birthday_cake.orders")}, ["order_id"], "order"),
    ]))
    a = "savings_goals"
    apps.append(_app(a, "Hũ tiết kiệm", "finance", "Tiết kiệm theo mục tiêu: tạo hũ, nạp và rút tiền từ số dư ví, tự động nạp", [
        _tool(a, "list_goals", "read", "Số dư ví và các hũ tiết kiệm (mục tiêu, đã có, hạn)", returns="wallet_balance, goals[]"),
        _tool(a, "create_goal", "write", "Tạo hũ tiết kiệm mới",
              {"name": _text("Tên hũ, ví dụ Du lịch Phú Quốc", fuzzy=True), "target": _money(), "deadline": _date()},
              ["name", "target"], "goal"),
        _tool(a, "deposit", "write", "Nạp tiền từ số dư ví vào một hũ",
              {"goal_id": _id("ID hũ, lấy từ savings_goals.list_goals", "savings_goals.goals"), "amount": _money()},
              ["goal_id", "amount"], "goal"),
        _tool(a, "withdraw", "write", "Rút tiền từ hũ về ví",
              {"goal_id": _id("ID hũ, lấy từ savings_goals.list_goals", "savings_goals.goals"), "amount": _money()},
              ["goal_id", "amount"], "goal"),
        _tool(a, "set_auto_save", "write", "Tự động nạp vào hũ mỗi tháng",
              {"goal_id": _id("ID hũ, lấy từ savings_goals.list_goals", "savings_goals.goals"), "amount": _money(),
               "day": _range(1, 28, "Ngày trong tháng, từ 1 đến 28")}, ["goal_id", "amount", "day"], "goal"),
    ]))
    a = "apartment"
    apps.append(_app(a, "Cư dân chung cư", "home", "Phí chung cư, đăng ký khách, đặt tiện ích chung và báo sự cố cho ban quản lý", [
        _tool(a, "list_fees", "read", "Các khoản phí (quản lý, nước, gửi xe), lọc theo trạng thái",
              {"status": _enum(["unpaid", "paid"])}, [], "fees[]"),
        _tool(a, "pay_fee", "write", "Đóng một khoản phí",
              {"fee_id": _id("ID khoản phí, lấy từ apartment.list_fees", "apartment.fees")}, ["fee_id"], "fee"),
        _tool(a, "register_guest", "write", "Đăng ký khách đến chơi với bảo vệ",
              {"name": _text("Tên khách, giữ nguyên như người dùng nói", fuzzy=True), "date": _date(),
               "plate": _text("Biển số xe của khách, nếu có, ví dụ 51G-123.45")}, ["name", "date"], "guest"),
        _tool(a, "list_amenities", "read", "Tiện ích chung (BBQ, phòng sinh hoạt, sân tennis...), giờ mở cửa và các giờ đã có người đặt",
              returns="amenities[]"),
        _tool(a, "book_amenity", "write", "Đặt tiện ích chung theo giờ",
              {"amenity_id": _id("ID tiện ích, lấy từ apartment.list_amenities", "apartment.amenities"), "start": _dt(),
               "hours": _int("Số giờ, số nguyên, mặc định 1")}, ["amenity_id", "start"], "booking"),
        _tool(a, "report_issue", "write", "Báo sự cố cho ban quản lý",
              {"category": _enum(["electricity", "water", "elevator", "cleaning", "security", "other"]),
               "description": _text("Mô tả sự cố, giữ nguyên như người dùng nói", fuzzy=True)}, ["category", "description"], "ticket"),
    ]))
    a = "school_bus"
    apps.append(_app(a, "Xe đưa đón học sinh", "family", "Lịch xe đưa đón của các con, báo nghỉ, đổi điểm đón và xem xe đang ở đâu", [
        _tool(a, "list_children", "read", "Các con dùng xe đưa đón: trường, điểm đón hiện tại", returns="children[]"),
        _tool(a, "list_trips", "read", "Các chuyến đưa đón, lọc theo con và ngày",
              {"child_id": _id("ID của bé, lấy từ school_bus.list_children", "school_bus.children"), "date": _date()},
              [], "trips[]"),
        _tool(a, "report_absence", "write", "Báo bé nghỉ một chuyến",
              {"trip_id": _id("ID chuyến, lấy từ school_bus.list_trips", "school_bus.trips"),
               "reason": _text("Lý do, giữ nguyên như người dùng nói", fuzzy=True)}, ["trip_id"], "trip"),
        _tool(a, "list_stops", "read", "Các điểm đón của tuyến, lọc theo tên/khu vực",
              {"near": _text("Tên điểm đón hoặc khu vực, ví dụ chung cư Sky Garden", fuzzy=True)}, [], "stops[]"),
        _tool(a, "change_stop", "write", "Đổi điểm đón của bé",
              {"child_id": _id("ID của bé, lấy từ school_bus.list_children", "school_bus.children"),
               "stop_id": _id("ID điểm đón, lấy từ school_bus.list_stops", "school_bus.stops")}, ["child_id", "stop_id"], "child"),
        _tool(a, "track_bus", "read", "Xe của một chuyến đang ở đâu, còn bao nhiêu phút tới điểm đón",
              {"trip_id": _id("ID chuyến, lấy từ school_bus.list_trips", "school_bus.trips")}, ["trip_id"], "eta_minutes"),
    ]))
    return apps


def train_apps() -> list[dict]:
    """The round-4 apps used for training (written in the second batch of round 4)."""
    return []


def v4_catalog() -> dict:
    return {"schema_version": "synthetic", "apps": heldout_apps() + train_apps()}


V4_APPS = [a["id"] for a in v4_catalog()["apps"]]
V4_TRAIN = [a for a in V4_APPS if a not in V4_HELDOUT]


def v4_modules(apps) -> list[Path]:
    """The app modules of `apps` and the helper modules they import (files starting with "_")."""
    return sorted(INVENTED_DIR.glob("_*.py")) + [INVENTED_DIR / f"{a}.py" for a in apps]
