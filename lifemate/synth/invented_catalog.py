"""Catalog entries of the invented apps (lifemate/synth/invented), written like the organisers' catalog: Vietnamese
descriptions, kinds, x-ref to the collection an ID comes from, x-match on free text, formats and minimums."""
from __future__ import annotations

from pathlib import Path

INVENTED_DIR = Path(__file__).resolve().parent / "invented"
DT = "ISO-8601 đầy đủ giây và offset múi giờ, ví dụ 2026-11-11T05:30:00+07:00"


def _id(desc, ref):
    return {"type": "string", "description": desc, "x-ref": ref}


def _date():
    return {"type": "string", "description": "YYYY-MM-DD, ví dụ 2026-11-29", "format": "date"}


def _dt():
    return {"type": "string", "description": DT, "format": "date-time"}


def _int(desc="Số nguyên, không dấu chấm hay phẩy, ví dụ 2"):
    return {"type": "integer", "description": desc, "exclusiveMinimum": 0}


def _money():
    return {"type": "integer", "description": "Số nguyên, không dấu chấm, phẩy hay đơn vị, ví dụ 1200000", "exclusiveMinimum": 0}


def _text(desc="", fuzzy=False):
    out = {"type": "string"}
    if desc:
        out["description"] = desc
    if fuzzy:
        out["x-match"] = "fuzzy"
    return out


def _enum(values, desc=""):
    out = {"type": "string", "enum": list(values)}
    if desc:
        out["description"] = desc
    return out


def _tool(app, name, kind, desc, props=None, required=(), returns=""):
    return {"name": f"{app}.{name}", "kind": kind, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": list(required)},
            "returns": returns, "app": app}


def _app(app_id, name_vi, group, desc, tools):
    return {"id": app_id, "name_vi": name_vi, "group": group, "description": desc, "tools": tools}


def invented_catalog() -> dict:
    a = "hotel_booking"
    hotel = _app(a, "Đặt phòng khách sạn", "travel", "Tìm và đặt phòng khách sạn, huỷ đặt phòng", [
        _tool(a, "search_hotels", "read", "Tìm khách sạn theo thành phố hoặc khu vực, lọc theo giá mỗi đêm",
              {"city": _text("Thành phố hoặc khu vực, ví dụ Đà Lạt"), "max_price": _money()}, ["city"], "hotels[]"),
        _tool(a, "book", "write", "Đặt phòng", {"hotel_id": _id("ID khách sạn, lấy từ hotel_booking.search_hotels", "hotel_booking.hotels"),
                                               "check_in": _date(), "nights": _int("Số đêm, số nguyên, ví dụ 2"), "rooms": _int("Số phòng, mặc định 1")},
              ["hotel_id", "check_in", "nights"], "reservation"),
        _tool(a, "my_reservations", "read", "Các phòng đã đặt", returns="reservations[]"),
        _tool(a, "cancel", "write", "Huỷ đặt phòng",
              {"reservation_id": _id("ID đặt phòng, lấy từ hotel_booking.my_reservations", "hotel_booking.reservations")}, ["reservation_id"]),
    ])
    a = "clinic_booking"
    clinic = _app(a, "Đặt lịch khám", "health", "Tìm bác sĩ, xem giờ trống và đặt lịch khám", [
        _tool(a, "find_doctors", "read", "Tìm bác sĩ theo chuyên khoa hoặc tên; bỏ trống để liệt kê tất cả",
              {"specialty": _text("Chuyên khoa hoặc tên bác sĩ, ví dụ nhi, răng hàm mặt")}, [], "doctors[]"),
        _tool(a, "available_slots", "read", "Khung giờ còn trống của một bác sĩ trong ngày",
              {"doctor_id": _id("ID bác sĩ, lấy từ clinic_booking.find_doctors", "clinic_booking.doctors"), "date": _date()},
              ["doctor_id", "date"], "slots[]"),
        _tool(a, "book", "write", "Đặt lịch khám vào một khung giờ trống",
              {"doctor_id": _id("ID bác sĩ, lấy từ clinic_booking.find_doctors", "clinic_booking.doctors"), "start": _dt(),
               "note": _text("Triệu chứng hoặc ghi chú cho bác sĩ", fuzzy=True)}, ["doctor_id", "start"], "appointment"),
        _tool(a, "my_appointments", "read", "Lịch khám đã đặt", returns="appointments[]"),
        _tool(a, "cancel", "write", "Huỷ lịch khám",
              {"appointment_id": _id("ID lịch khám, lấy từ clinic_booking.my_appointments", "clinic_booking.appointments")}, ["appointment_id"]),
    ])
    a = "table_booking"
    table = _app(a, "Đặt bàn nhà hàng", "food", "Tìm nhà hàng và đặt bàn", [
        _tool(a, "search", "read", "Tìm nhà hàng theo tên/món và khu vực",
              {"query": _text("Tên nhà hàng hoặc món, ví dụ lẩu"), "near": _text("Khu vực, ví dụ Hồ Tây", fuzzy=True)}, [], "restaurants[]"),
        _tool(a, "reserve", "write", "Đặt bàn",
              {"restaurant_id": _id("ID nhà hàng, lấy từ table_booking.search", "table_booking.restaurants"), "time": _dt(),
               "people": _int("Số người, số nguyên, ví dụ 4"), "note": _text("Yêu cầu thêm, ví dụ phòng riêng", fuzzy=True)},
              ["restaurant_id", "time", "people"], "reservation"),
        _tool(a, "list_reservations", "read", "Các bàn đã đặt", returns="reservations[]"),
        _tool(a, "cancel", "write", "Huỷ đặt bàn",
              {"reservation_id": _id("ID đặt bàn, lấy từ table_booking.list_reservations", "table_booking.reservations")}, ["reservation_id"]),
    ])
    a = "car_rental"
    car = _app(a, "Thuê xe tự lái", "mobility", "Thuê ô tô tự lái theo ngày", [
        _tool(a, "search", "read", "Xe còn trống ở một thành phố, lọc theo số chỗ tối thiểu",
              {"city": _text("Thành phố, ví dụ Đà Nẵng"), "seats": _int("Số chỗ tối thiểu, ví dụ 7")}, ["city"], "cars[]"),
        _tool(a, "book", "write", "Đặt thuê xe",
              {"car_id": _id("ID xe, lấy từ car_rental.search", "car_rental.cars"), "from_date": _date(), "days": _int("Số ngày thuê, ví dụ 3")},
              ["car_id", "from_date", "days"], "rental"),
        _tool(a, "my_rentals", "read", "Các xe đã thuê", returns="rentals[]"),
        _tool(a, "cancel", "write", "Huỷ thuê xe", {"rental_id": _id("ID lượt thuê, lấy từ car_rental.my_rentals", "car_rental.rentals")}, ["rental_id"]),
    ])
    a = "pet_care"
    pet = _app(a, "Chăm sóc thú cưng", "home", "Hồ sơ thú cưng, nhật ký chăm sóc, đặt lịch tắm/cắt tỉa", [
        _tool(a, "list_pets", "read", "Danh sách thú cưng", returns="pets[]"),
        _tool(a, "log_activity", "write", "Ghi nhật ký chăm sóc (cho ăn, dắt đi dạo, tắm, uống thuốc)",
              {"pet_id": _id("ID thú cưng, lấy từ pet_care.list_pets", "pet_care.pets"), "activity": _enum(["feed", "walk", "bath", "medicine"],
               "feed: cho ăn; walk: dắt đi dạo; bath: tắm; medicine: cho uống thuốc"), "note": _text("Ghi chú", fuzzy=True)},
              ["pet_id", "activity"], "log"),
        _tool(a, "book_grooming", "write", "Đặt lịch tắm/cắt tỉa ở tiệm",
              {"pet_id": _id("ID thú cưng, lấy từ pet_care.list_pets", "pet_care.pets"), "time": _dt(),
               "service": _enum(["bath", "haircut", "full"], "bath: tắm; haircut: cắt tỉa lông; full: trọn gói")}, ["pet_id", "time"], "grooming"),
    ])
    a = "laundry"
    laundry = _app(a, "Giặt ủi", "home", "Đặt giặt ủi lấy tận nhà", [
        _tool(a, "schedule_pickup", "write", "Hẹn lấy đồ giặt tại nhà",
              {"pickup_time": _dt(), "bags": _int("Số túi đồ, ví dụ 2"),
               "service": _enum(["wash_fold", "dry_clean", "iron"], "wash_fold: giặt sấy gấp; dry_clean: giặt khô; iron: chỉ ủi")},
              ["pickup_time", "bags"], "order"),
        _tool(a, "list_orders", "read", "Các đơn giặt ủi", returns="orders[]"),
        _tool(a, "cancel_order", "write", "Huỷ đơn chưa lấy đồ", {"order_id": _id("ID đơn, lấy từ laundry.list_orders", "laundry.orders")}, ["order_id"]),
    ])
    a = "traffic_fines"
    fines = _app(a, "Tra cứu phạt nguội", "finance", "Tra cứu và nộp phạt vi phạm giao thông", [
        _tool(a, "list_vehicles", "read", "Các xe đã đăng ký trong app", returns="vehicles[]"),
        _tool(a, "check_fines", "read", "Tra cứu lỗi phạt nguội theo biển số",
              {"plate": _text("Biển số xe, ví dụ 30A-123.45")}, ["plate"], "fines[]"),
        _tool(a, "pay_fine", "write", "Nộp phạt",
              {"fine_id": _id("ID lỗi phạt, lấy từ traffic_fines.check_fines", "traffic_fines.fines"),
               "method": _enum(["ewallet", "bank"], "Phương thức thanh toán")}, ["fine_id", "method"], "payment"),
    ])
    a = "air_quality"
    air = _app(a, "Chất lượng không khí", "information", "Chỉ số AQI hiện tại và dự báo", [
        _tool(a, "get_aqi", "read", "AQI hiện tại theo địa điểm; bỏ trống để xem mọi điểm đo",
              {"location": _text("Thành phố hoặc quận, ví dụ Cầu Giấy")}, [], "readings[]"),
        _tool(a, "get_forecast", "read", "Dự báo AQI theo ngày", {"location": _text("Thành phố hoặc quận"), "date": _date()}, [], "forecast[]"),
    ])
    a = "sports"
    sports = _app(a, "Thể thao", "media", "Lịch thi đấu, kết quả, theo dõi đội bóng", [
        _tool(a, "get_matches", "read", "Trận đấu theo đội và/hoặc ngày", {"team": _text("Tên đội, ví dụ Việt Nam"), "date": _date()}, [], "matches[]"),
        _tool(a, "follow_team", "write", "Theo dõi một đội", {"team": _text("Tên đội")}, ["team"], "followed[]"),
        _tool(a, "set_match_alert", "write", "Nhận thông báo khi trận đấu bắt đầu",
              {"match_id": _id("ID trận đấu, lấy từ sports.get_matches", "sports.matches")}, ["match_id"], "alert"),
    ])
    a = "home_delivery"
    delivery = _app(a, "Giao gas, nước", "shopping", "Đặt bình gas, nước uống giao tận nhà", [
        _tool(a, "list_products", "read", "Sản phẩm giao tận nhà", {"type": _enum(["gas", "water"], "gas: bình gas; water: nước uống")}, [], "products[]"),
        _tool(a, "order", "write", "Đặt giao hàng",
              {"product_id": _id("ID sản phẩm, lấy từ home_delivery.list_products", "home_delivery.products"), "quantity": _int(),
               "delivery_time": _dt()}, ["product_id", "quantity"], "order"),
        _tool(a, "list_orders", "read", "Các đơn đã đặt", returns="orders[]"),
        _tool(a, "cancel_order", "write", "Huỷ đơn", {"order_id": _id("ID đơn, lấy từ home_delivery.list_orders", "home_delivery.orders")}, ["order_id"]),
    ])
    a = "school_portal"
    school = _app(a, "Sổ liên lạc điện tử", "personal", "Điểm, thời khoá biểu của con và nhắn giáo viên chủ nhiệm", [
        _tool(a, "list_children", "read", "Các con đã liên kết", returns="children[]"),
        _tool(a, "get_grades", "read", "Điểm của con, lọc theo môn",
              {"child_id": _id("ID học sinh, lấy từ school_portal.list_children", "school_portal.children"), "subject": _text("Môn học, ví dụ Toán")},
              ["child_id"], "grades[]"),
        _tool(a, "get_timetable", "read", "Thời khoá biểu của con trong một ngày",
              {"child_id": _id("ID học sinh, lấy từ school_portal.list_children", "school_portal.children"), "date": _date()},
              ["child_id", "date"], "timetable[]"),
        _tool(a, "message_teacher", "write", "Nhắn giáo viên chủ nhiệm của con",
              {"child_id": _id("ID học sinh, lấy từ school_portal.list_children", "school_portal.children"), "content": _text("Nội dung", fuzzy=True)},
              ["child_id", "content"], "message"),
    ])
    a = "gym_classes"
    gym = _app(a, "Lớp tập phòng gym", "health", "Lịch lớp nhóm (yoga, zumba, boxing...) và đặt chỗ", [
        _tool(a, "list_classes", "read", "Lớp theo ngày và/hoặc loại", {"date": _date(), "type": _text("Loại lớp, ví dụ yoga")}, [], "classes[]"),
        _tool(a, "book_class", "write", "Đặt chỗ một lớp", {"class_id": _id("ID lớp, lấy từ gym_classes.list_classes", "gym_classes.classes")},
              ["class_id"], "booking"),
        _tool(a, "my_bookings", "read", "Các lớp đã đặt", returns="bookings[]"),
        _tool(a, "cancel_booking", "write", "Huỷ chỗ đã đặt",
              {"booking_id": _id("ID lượt đặt, lấy từ gym_classes.my_bookings", "gym_classes.bookings")}, ["booking_id"]),
    ])
    return {"schema_version": "synthetic", "apps": [hotel, clinic, table, car, pet, laundry, fines, air, sports, delivery, school, gym]}


INVENTED_APPS = [a["id"] for a in invented_catalog()["apps"]]


def invented_modules() -> list[Path]:
    return [INVENTED_DIR / f"{a}.py" for a in INVENTED_APPS]
