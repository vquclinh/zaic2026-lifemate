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


def _tool(app, name, kind, desc, props=None, required=(), returns="", one_of=None):
    params = {"type": "object", "properties": props or {}, "required": list(required)}
    if one_of:
        params["x-one-of"] = [list(g) for g in one_of]
    return {"name": f"{app}.{name}", "kind": kind, "description": desc, "parameters": params, "returns": returns, "app": app}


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
    return {"schema_version": "synthetic", "apps": [hotel, clinic, table, car, pet, laundry, fines, air, sports, delivery, school, gym]
            + more_apps()}


def _bool(desc=""):
    out = {"type": "boolean"}
    if desc:
        out["description"] = desc
    return out


def _number(desc="Số, dấu chấm thập phân, ví dụ 1.5"):
    return {"type": "number", "description": desc, "exclusiveMinimum": 0}


def _range(lo, hi, desc):
    return {"type": "integer", "description": desc, "minimum": lo, "maximum": hi}


def more_apps() -> list[dict]:
    """The second batch of invented apps (everyday Vietnamese services that neither train nor the public test has)."""
    apps = []
    a = "mobile_carrier"
    apps.append(_app(a, "Nhà mạng di động", "communication", "Tài khoản thuê bao, gói cước data/thoại, đăng ký và huỷ gói", [
        _tool(a, "get_account", "read", "Số dư tài khoản chính, data và phút gọi còn lại, các gói đang dùng", returns="account, subscriptions[]"),
        _tool(a, "list_packages", "read", "Các gói cước có thể đăng ký, lọc theo loại",
              {"type": _enum(["data", "call", "combo"], "data: gói data; call: gói gọi; combo: data kèm gọi")}, [], "packages[]"),
        _tool(a, "register_package", "write", "Đăng ký gói cước, trừ tiền tài khoản chính",
              {"package_id": _id("ID gói, lấy từ mobile_carrier.list_packages", "mobile_carrier.packages"),
               "auto_renew": _bool("Tự gia hạn khi hết hạn, mặc định true")}, ["package_id"], "subscription"),
        _tool(a, "cancel_package", "write", "Huỷ gói đang dùng",
              {"subscription_id": _id("ID gói đang dùng, lấy từ mobile_carrier.get_account", "mobile_carrier.subscriptions")}, ["subscription_id"]),
    ]))
    a = "expense_tracker"
    cats = ["food", "transport", "shopping", "bills", "health", "education", "entertainment", "family", "salary", "other"]
    cat_desc = ("food: ăn uống; transport: đi lại, xăng xe; shopping: mua sắm; bills: điện nước, hoá đơn; health: y tế, thuốc; "
                "education: học hành; entertainment: giải trí; family: gia đình, hiếu hỉ; salary: lương; other: khác")
    apps.append(_app(a, "Sổ thu chi", "finance", "Ghi thu chi cá nhân, xem tổng theo tháng, đặt ngân sách", [
        _tool(a, "add_entry", "write", "Ghi một khoản chi hoặc thu",
              {"type": _enum(["expense", "income"], "expense: khoản chi; income: khoản thu"), "amount": _money(),
               "category": _enum(cats, cat_desc), "note": _text("Ghi chú, ví dụ ăn sáng", fuzzy=True),
               "date": {**_date(), "description": "YYYY-MM-DD; bỏ trống là hôm nay"}}, ["type", "amount", "category"], "entry"),
        _tool(a, "list_entries", "read", "Các khoản đã ghi, lọc theo khoảng ngày và danh mục",
              {"from_date": _date(), "to_date": _date(), "category": _enum(cats, cat_desc)}, [], "entries[]"),
        _tool(a, "get_summary", "read", "Tổng thu, tổng chi theo danh mục và ngân sách của một tháng",
              {"month": {"type": "string", "description": "YYYY-MM, ví dụ 2026-11; bỏ trống là tháng này"}}, [], "summary"),
        _tool(a, "set_budget", "write", "Đặt ngân sách chi tiêu tháng cho một danh mục",
              {"category": _enum(cats, cat_desc), "amount": _money(),
               "month": {"type": "string", "description": "YYYY-MM, ví dụ 2026-11; bỏ trống là tháng này"}}, ["category", "amount"], "budget"),
        _tool(a, "delete_entry", "write", "Xoá một khoản đã ghi",
              {"entry_id": _id("ID khoản, lấy từ expense_tracker.list_entries", "expense_tracker.entries")}, ["entry_id"]),
    ]))
    a = "toll_account"
    apps.append(_app(a, "Thu phí không dừng", "mobility", "Tài khoản thu phí không dừng (ETC): số dư, lượt qua trạm, nạp tiền", [
        _tool(a, "get_account", "read", "Số dư tài khoản và các xe đã gắn thẻ", returns="account, vehicles[]"),
        _tool(a, "list_trips", "read", "Các lượt qua trạm thu phí, lọc theo xe và từ ngày",
              {"vehicle_id": _id("ID xe, lấy từ toll_account.get_account", "toll_account.vehicles"), "from_date": _date()}, [], "trips[]"),
        _tool(a, "topup", "write", "Nạp tiền vào tài khoản thu phí",
              {"amount": _money(), "source": _enum(["bank", "ewallet"], "bank: tài khoản ngân hàng liên kết; ewallet: ví điện tử")},
              ["amount", "source"], "balance"),
        _tool(a, "set_low_balance_alert", "write", "Báo khi số dư xuống dưới ngưỡng",
              {"threshold": _money()}, ["threshold"]),
    ]))
    a = "public_services"
    apps.append(_app(a, "Dịch vụ công", "personal", "Tra cứu thủ tục hành chính, đặt lịch hẹn ở bộ phận một cửa, theo dõi hồ sơ", [
        _tool(a, "search_procedures", "read", "Tìm thủ tục theo tên, ví dụ căn cước, tạm trú, hộ chiếu",
              {"query": _text("Tên thủ tục hoặc cơ quan")}, ["query"], "procedures[]"),
        _tool(a, "book_appointment", "write", "Đặt lịch hẹn nộp hồ sơ một thủ tục",
              {"procedure_id": _id("ID thủ tục, lấy từ public_services.search_procedures", "public_services.procedures"), "date": _date(),
               "session": _enum(["morning", "afternoon"], "morning: buổi sáng; afternoon: buổi chiều; mặc định buổi sáng")},
              ["procedure_id", "date"], "appointment"),
        _tool(a, "my_appointments", "read", "Các lịch hẹn đã đặt", returns="appointments[]"),
        _tool(a, "cancel_appointment", "write", "Huỷ lịch hẹn",
              {"appointment_id": _id("ID lịch hẹn, lấy từ public_services.my_appointments", "public_services.appointments")}, ["appointment_id"]),
        _tool(a, "list_applications", "read", "Các hồ sơ đã nộp và tình trạng xử lý", returns="applications[]"),
    ]))
    a = "lunar_calendar"
    apps.append(_app(a, "Lịch âm", "information", "Đổi ngày dương sang âm và âm sang dương, tên can chi", [
        _tool(a, "solar_to_lunar", "read", "Ngày âm lịch của một ngày dương lịch", {"date": _date()}, ["date"], "lunar"),
        _tool(a, "lunar_to_solar", "read", "Ngày dương lịch của một ngày âm lịch",
              {"day": _range(1, 30, "Ngày âm, số nguyên 1 đến 30"), "month": _range(1, 12, "Tháng âm, số nguyên 1 đến 12"),
               "year": {"type": "integer", "description": "Năm âm lịch, ví dụ 2026; bỏ trống là năm âm lịch hiện tại"},
               "leap_month": _bool("true nếu là tháng nhuận")}, ["day", "month"], "date"),
    ]))
    a = "phone_settings"
    apps.append(_app(a, "Cài đặt điện thoại", "device", "Kết nối, âm thanh, màn hình và pin của điện thoại", [
        _tool(a, "get_status", "read", "Trạng thái kết nối, âm lượng, độ sáng, pin", returns="connectivity, sound, display, battery"),
        _tool(a, "set_connectivity", "write", "Bật/tắt một kết nối",
              {"feature": _enum(["wifi", "bluetooth", "mobile_data", "airplane", "hotspot"],
                                "wifi; bluetooth; mobile_data: dữ liệu di động 4G/5G; airplane: chế độ máy bay; hotspot: phát wifi"),
               "enabled": _bool("true để bật, false để tắt")}, ["feature", "enabled"]),
        _tool(a, "set_level", "write", "Đặt mức âm lượng hoặc độ sáng màn hình",
              {"target": _enum(["volume", "brightness"], "volume: âm lượng; brightness: độ sáng"), "level": _range(0, 100, "Mức 0 đến 100 (%)")},
              ["target", "level"]),
        _tool(a, "set_sound_mode", "write", "Chế độ âm thanh",
              {"mode": _enum(["ring", "vibrate", "silent", "do_not_disturb"], "ring: đổ chuông; vibrate: rung; silent: im lặng; do_not_disturb: không làm phiền")},
              ["mode"]),
        _tool(a, "set_battery_saver", "write", "Bật/tắt chế độ tiết kiệm pin", {"enabled": _bool("true để bật, false để tắt")}, ["enabled"]),
    ]))
    a = "timer"
    apps.append(_app(a, "Hẹn giờ", "planning", "Hẹn giờ đếm ngược", [
        _tool(a, "start", "write", "Bắt đầu hẹn giờ đếm ngược. Bắt buộc một trong: minutes hoặc seconds",
              {"minutes": _int("Số phút, số nguyên, ví dụ 15"), "seconds": _int("Số giây, số nguyên, ví dụ 90"),
               "label": _text("Tên hẹn giờ, ví dụ luộc trứng", fuzzy=True)}, [], "timer", one_of=[["minutes"], ["seconds"]]),
        _tool(a, "list", "read", "Các hẹn giờ đang chạy", returns="timers[]"),
        _tool(a, "cancel", "write", "Huỷ hẹn giờ", {"timer_id": _id("ID hẹn giờ, lấy từ timer.list", "timer.timers")}, ["timer_id"]),
    ]))
    a = "cinema"
    apps.append(_app(a, "Đặt vé xem phim", "media", "Phim đang chiếu, suất chiếu và đặt vé rạp", [
        _tool(a, "now_showing", "read", "Phim đang chiếu, lọc theo tên hoặc thể loại", {"query": _text("Tên phim hoặc thể loại, ví dụ hoạt hình")}, [], "movies[]"),
        _tool(a, "showtimes", "read", "Suất chiếu của một phim trong ngày, lọc theo rạp",
              {"movie_id": _id("ID phim, lấy từ cinema.now_showing", "cinema.movies"), "date": _date(), "cinema": _text("Tên rạp, ví dụ CGV Vincom Bà Triệu")},
              ["movie_id", "date"], "showtimes[]"),
        _tool(a, "book", "write", "Đặt vé một suất chiếu",
              {"showtime_id": _id("ID suất chiếu, lấy từ cinema.showtimes", "cinema.showtimes"), "quantity": _int("Số vé, ví dụ 2"),
               "seat_type": _enum(["standard", "vip", "couple"], "standard: ghế thường; vip: ghế VIP; couple: ghế đôi; mặc định ghế thường")},
              ["showtime_id", "quantity"], "ticket"),
        _tool(a, "my_tickets", "read", "Vé đã đặt", returns="tickets[]"),
        _tool(a, "cancel_ticket", "write", "Huỷ vé", {"ticket_id": _id("ID vé, lấy từ cinema.my_tickets", "cinema.tickets")}, ["ticket_id"]),
    ]))
    a = "home_repair"
    apps.append(_app(a, "Thợ sửa chữa tại nhà", "home", "Đặt thợ điện, nước, điện lạnh, sửa đồ gia dụng tới nhà", [
        _tool(a, "list_services", "read", "Dịch vụ sửa chữa theo nhóm",
              {"category": _enum(["electric", "plumbing", "aircon", "appliance", "locksmith"],
                                 "electric: điện; plumbing: nước, ống nước; aircon: máy lạnh/điều hoà; appliance: đồ gia dụng; locksmith: khoá")},
              [], "services[]"),
        _tool(a, "book_repair", "write", "Đặt thợ tới nhà",
              {"service_id": _id("ID dịch vụ, lấy từ home_repair.list_services", "home_repair.services"), "time": _dt(),
               "note": _text("Mô tả hư hỏng, ví dụ máy lạnh chảy nước", fuzzy=True)}, ["service_id", "time"], "request"),
        _tool(a, "my_requests", "read", "Các lần đặt thợ", returns="requests[]"),
        _tool(a, "cancel_request", "write", "Huỷ lần đặt thợ",
              {"request_id": _id("ID lần đặt, lấy từ home_repair.my_requests", "home_repair.requests")}, ["request_id"]),
    ]))
    a = "house_cleaning"
    apps.append(_app(a, "Giúp việc theo giờ", "home", "Đặt người giúp việc dọn nhà, nấu ăn theo giờ", [
        _tool(a, "book", "write", "Đặt giúp việc",
              {"start": _dt(), "hours": _int("Số giờ làm, số nguyên, ví dụ 3"),
               "service": _enum(["cleaning", "cooking", "deep_cleaning"], "cleaning: dọn dẹp; cooking: nấu ăn; deep_cleaning: tổng vệ sinh; mặc định dọn dẹp"),
               "note": _text("Ghi chú cho người giúp việc", fuzzy=True)}, ["start", "hours"], "booking"),
        _tool(a, "my_bookings", "read", "Các lịch giúp việc", returns="bookings[]"),
        _tool(a, "cancel", "write", "Huỷ lịch chưa làm", {"booking_id": _id("ID lịch, lấy từ house_cleaning.my_bookings", "house_cleaning.bookings")}, ["booking_id"]),
        _tool(a, "rate_helper", "write", "Đánh giá người giúp việc của một lịch đã làm xong",
              {"booking_id": _id("ID lịch, lấy từ house_cleaning.my_bookings", "house_cleaning.bookings"), "stars": _range(1, 5, "Số sao 1 đến 5")},
              ["booking_id", "stars"]),
    ]))
    a = "connected_car"
    apps.append(_app(a, "Xe điện của tôi", "mobility", "Điều khiển xe điện từ xa và tìm trạm sạc", [
        _tool(a, "get_status", "read", "Pin, quãng đường còn đi được, khoá cửa, điều hoà của xe", returns="car"),
        _tool(a, "set_lock", "write", "Khoá/mở khoá xe", {"locked": _bool("true để khoá, false để mở khoá")}, ["locked"]),
        _tool(a, "set_climate", "write", "Bật/tắt điều hoà xe, đặt nhiệt độ",
              {"power": _enum(["on", "off"]), "temperature": _range(16, 30, "Nhiệt độ °C, số nguyên 16 đến 30")}, ["power"]),
        _tool(a, "set_charge_limit", "write", "Giới hạn mức sạc pin", {"percent": _range(50, 100, "Phần trăm, số nguyên 50 đến 100")}, ["percent"]),
        _tool(a, "find_chargers", "read", "Trạm sạc, gần nhất trước; lọc theo tên hoặc khu vực",
              {"near": _text("Khu vực hoặc tên trạm, ví dụ Vincom Thảo Điền")}, [], "chargers[]"),
        _tool(a, "reserve_charger", "write", "Giữ một cổng sạc",
              {"charger_id": _id("ID trạm, lấy từ connected_car.find_chargers", "connected_car.chargers"), "time": _dt()}, ["charger_id", "time"], "reservation"),
    ]))
    a = "baby_tracker"
    apps.append(_app(a, "Nhật ký em bé", "health", "Ghi cữ bú, giấc ngủ, thay tã của bé", [
        _tool(a, "list_babies", "read", "Các bé trong nhật ký", returns="babies[]"),
        _tool(a, "log_feeding", "write", "Ghi một cữ bú/ăn",
              {"baby_id": _id("ID bé, lấy từ baby_tracker.list_babies", "baby_tracker.babies"),
               "kind": _enum(["breast", "formula", "solid"], "breast: bú mẹ; formula: sữa công thức; solid: ăn dặm"),
               "amount_ml": _int("Số ml, số nguyên, ví dụ 120"), "time": {**_dt(), "description": f"{DT}; bỏ trống là bây giờ"}},
              ["baby_id", "kind"], "feeding"),
        _tool(a, "log_sleep", "write", "Ghi một giấc ngủ",
              {"baby_id": _id("ID bé, lấy từ baby_tracker.list_babies", "baby_tracker.babies"), "start": _dt(), "end": _dt()},
              ["baby_id", "start"], "sleep"),
        _tool(a, "log_diaper", "write", "Ghi một lần thay tã",
              {"baby_id": _id("ID bé, lấy từ baby_tracker.list_babies", "baby_tracker.babies"),
               "kind": _enum(["wet", "dirty", "both"], "wet: tã ướt; dirty: tã bẩn; both: cả hai"),
               "time": {**_dt(), "description": f"{DT}; bỏ trống là bây giờ"}}, ["baby_id", "kind"], "diaper"),
        _tool(a, "day_summary", "read", "Tổng hợp cữ bú, giấc ngủ, thay tã của bé trong một ngày",
              {"baby_id": _id("ID bé, lấy từ baby_tracker.list_babies", "baby_tracker.babies"), "date": _date()}, ["baby_id", "date"], "summary"),
    ]))
    a = "insurance"
    ptypes = _enum(["health", "car", "motorbike", "home", "travel"], "health: sức khoẻ; car: ô tô; motorbike: xe máy; home: nhà; travel: du lịch")
    apps.append(_app(a, "Bảo hiểm", "finance", "Hợp đồng bảo hiểm, gia hạn và yêu cầu bồi thường", [
        _tool(a, "list_policies", "read", "Các hợp đồng bảo hiểm, lọc theo loại", {"type": ptypes}, [], "policies[]"),
        _tool(a, "renew_policy", "write", "Gia hạn hợp đồng",
              {"policy_id": _id("ID hợp đồng, lấy từ insurance.list_policies", "insurance.policies"), "years": _int("Số năm, mặc định 1")},
              ["policy_id"], "policy"),
        _tool(a, "file_claim", "write", "Gửi yêu cầu bồi thường",
              {"policy_id": _id("ID hợp đồng, lấy từ insurance.list_policies", "insurance.policies"), "incident_date": _date(),
               "amount": _money(), "description": _text("Mô tả sự việc", fuzzy=True)}, ["policy_id", "incident_date", "amount"], "claim"),
        _tool(a, "list_claims", "read", "Các yêu cầu bồi thường đã gửi và tình trạng", returns="claims[]"),
    ]))
    a = "pharmacy"
    apps.append(_app(a, "Nhà thuốc online", "health", "Mua thuốc không kê đơn và đồ y tế giao tận nhà", [
        _tool(a, "search", "read", "Tìm sản phẩm theo tên hoặc công dụng, ví dụ hạ sốt", {"query": _text("Tên hoặc công dụng")}, ["query"], "products[]"),
        _tool(a, "place_order", "write", "Đặt mua",
              {"items": {"type": "array", "description": "Các sản phẩm, ví dụ [{\"product_id\": \"pr_01\", \"quantity\": 2}]",
                         "items": {"type": "object", "properties": {"product_id": {"type": "string", "description": "ID sản phẩm, lấy từ pharmacy.search"},
                                                                    "quantity": {"type": "integer"}}, "required": ["product_id", "quantity"]}},
               "delivery": _enum(["standard", "express"], "standard: giao thường; express: giao nhanh 2 giờ")}, ["items", "delivery"], "order"),
        _tool(a, "my_orders", "read", "Đơn đã đặt", returns="orders[]"),
        _tool(a, "cancel_order", "write", "Huỷ đơn chưa giao", {"order_id": _id("ID đơn, lấy từ pharmacy.my_orders", "pharmacy.orders")}, ["order_id"]),
    ]))
    a = "photo_gallery"
    apps.append(_app(a, "Thư viện ảnh", "media", "Tìm ảnh theo nơi chụp, người, ngày và sắp xếp album", [
        _tool(a, "search_photos", "read", "Tìm ảnh theo nơi chụp, người trong ảnh hoặc chủ đề, và khoảng ngày",
              {"query": _text("Nơi chụp, tên người hoặc chủ đề, ví dụ Đà Lạt"), "from_date": _date(), "to_date": _date()}, [], "photos[]"),
        _tool(a, "list_albums", "read", "Các album", returns="albums[]"),
        _tool(a, "create_album", "write", "Tạo album mới, có thể kèm ảnh",
              {"name": _text("Tên album", fuzzy=True),
               "photo_ids": {"type": "array", "items": {"type": "string"}, "description": "Danh sách ID ảnh, lấy từ photo_gallery.search_photos"}},
              ["name"], "album"),
        _tool(a, "add_to_album", "write", "Thêm ảnh vào album có sẵn",
              {"album_id": _id("ID album, lấy từ photo_gallery.list_albums", "photo_gallery.albums"),
               "photo_ids": {"type": "array", "items": {"type": "string"}, "description": "Danh sách ID ảnh, lấy từ photo_gallery.search_photos"}},
              ["album_id", "photo_ids"], "album"),
    ]))
    a = "salon_spa"
    apps.append(_app(a, "Salon & spa", "personal", "Đặt lịch cắt tóc, làm móng, spa", [
        _tool(a, "search_salons", "read", "Tìm salon/spa theo tên hoặc loại và khu vực",
              {"query": _text("Tên hoặc loại, ví dụ cắt tóc, nail, spa"), "near": _text("Khu vực, ví dụ Cầu Giấy")}, [], "salons[]"),
        _tool(a, "list_services", "read", "Dịch vụ và giá của một salon",
              {"salon_id": _id("ID salon, lấy từ salon_spa.search_salons", "salon_spa.salons")}, ["salon_id"], "services[]"),
        _tool(a, "book", "write", "Đặt lịch một dịch vụ",
              {"salon_id": _id("ID salon, lấy từ salon_spa.search_salons", "salon_spa.salons"),
               "service_id": _id("ID dịch vụ, lấy từ salon_spa.list_services", "salon_spa.services"), "time": _dt()},
              ["salon_id", "service_id", "time"], "appointment"),
        _tool(a, "my_appointments", "read", "Lịch đã đặt", returns="appointments[]"),
        _tool(a, "cancel_appointment", "write", "Huỷ lịch",
              {"appointment_id": _id("ID lịch, lấy từ salon_spa.my_appointments", "salon_spa.appointments")}, ["appointment_id"]),
    ]))
    a = "power_outage"
    apps.append(_app(a, "Lịch cắt điện", "information", "Lịch tạm ngừng cấp điện theo khu vực", [
        _tool(a, "get_outages", "read", "Lịch cắt điện theo khu vực và ngày",
              {"area": _text("Phường, quận hoặc khu vực, ví dụ Thủ Đức"), "date": _date()}, [], "outages[]"),
        _tool(a, "subscribe_area", "write", "Nhận thông báo cắt điện của một khu vực", {"area": _text("Phường, quận hoặc khu vực")}, ["area"]),
    ]))
    a = "marketplace"
    mcats = _enum(["electronics", "home", "vehicle", "fashion", "baby", "other"],
                  "electronics: đồ điện tử; home: đồ gia dụng, nội thất; vehicle: xe cộ; fashion: thời trang; baby: mẹ và bé; other: khác")
    apps.append(_app(a, "Chợ đồ cũ", "shopping", "Mua bán đồ cũ: tìm, lưu tin, nhắn người bán, đăng bán", [
        _tool(a, "search", "read", "Tìm tin đang bán, rẻ nhất trước",
              {"query": _text("Món cần tìm, ví dụ xe đạp"), "max_price": _money(), "area": _text("Khu vực, ví dụ Quận 7")}, ["query"], "listings[]"),
        _tool(a, "save_listing", "write", "Lưu tin", {"listing_id": _id("ID tin, lấy từ marketplace.search", "marketplace.listings")}, ["listing_id"]),
        _tool(a, "message_seller", "write", "Nhắn người bán",
              {"listing_id": _id("ID tin, lấy từ marketplace.search", "marketplace.listings"), "content": _text("Nội dung", fuzzy=True)},
              ["listing_id", "content"], "message"),
        _tool(a, "post_listing", "write", "Đăng bán một món",
              {"title": _text("Tên món", fuzzy=True), "price": _money(), "category": mcats, "description": _text("Mô tả", fuzzy=True)},
              ["title", "price", "category"], "listing"),
        _tool(a, "my_listings", "read", "Tin đăng của tôi", returns="listings[]"),
        _tool(a, "mark_sold", "write", "Đánh dấu tin của tôi đã bán",
              {"listing_id": _id("ID tin, lấy từ marketplace.my_listings", "marketplace.listings")}, ["listing_id"]),
    ]))
    a = "health_metrics"
    mtypes = _enum(["blood_pressure", "blood_sugar", "weight", "heart_rate", "temperature"],
                   "blood_pressure: huyết áp; blood_sugar: đường huyết; weight: cân nặng; heart_rate: nhịp tim; temperature: nhiệt độ cơ thể")
    apps.append(_app(a, "Chỉ số sức khoẻ", "health", "Ghi và xem lại huyết áp, đường huyết, cân nặng, nhịp tim, nhiệt độ", [
        _tool(a, "log", "write", "Ghi một lần đo",
              {"type": mtypes, "value": _number("Giá trị đo, dấu chấm thập phân, ví dụ 62.5; huyết áp: số trên (tâm thu)"),
               "value2": _int("Chỉ cho huyết áp: số dưới (tâm trương), ví dụ 80"), "time": {**_dt(), "description": f"{DT}; bỏ trống là bây giờ"}},
              ["type", "value"], "measurement"),
        _tool(a, "history", "read", "Các lần đo, lọc theo loại và từ ngày", {"type": mtypes, "from_date": _date()}, [], "measurements[]"),
    ]))
    a = "family_locator"
    apps.append(_app(a, "Định vị gia đình", "communication", "Xem vị trí người thân và báo khi tới/rời một nơi", [
        _tool(a, "list_members", "read", "Thành viên gia đình chia sẻ vị trí", returns="members[]"),
        _tool(a, "get_location", "read", "Vị trí hiện tại của một thành viên",
              {"member_id": _id("ID thành viên, lấy từ family_locator.list_members", "family_locator.members")}, ["member_id"], "member"),
        _tool(a, "set_place_alert", "write", "Báo khi thành viên tới hoặc rời một nơi",
              {"member_id": _id("ID thành viên, lấy từ family_locator.list_members", "family_locator.members"),
               "location": _text("Nơi, ví dụ nhà, trường", fuzzy=True), "event": _enum(["arrive", "leave"], "arrive: khi tới; leave: khi rời")},
              ["member_id", "location", "event"], "alert"),
        _tool(a, "request_checkin", "write", "Gửi yêu cầu thành viên báo vị trí",
              {"member_id": _id("ID thành viên, lấy từ family_locator.list_members", "family_locator.members")}, ["member_id"]),
    ]))
    a = "courier"
    apps.append(_app(a, "Gửi hàng", "shopping", "Báo giá, tạo đơn gửi hàng (có thu hộ) và huỷ đơn", [
        _tool(a, "get_quote", "read", "Phí gửi theo cân nặng",
              {"weight_kg": _number("Cân nặng kg, dấu chấm thập phân, ví dụ 1.5"), "service": _enum(["standard", "express"], "standard: thường; express: nhanh")},
              ["weight_kg"], "quotes[]"),
        _tool(a, "create_shipment", "write", "Tạo đơn gửi hàng, shipper tới lấy hàng",
              {"receiver_name": _text("Tên người nhận", fuzzy=True), "receiver_phone": {"type": "string", "description": "Số điện thoại người nhận, giữ nguyên chuỗi, ví dụ 09123456785; lấy từ contacts.search nếu là người quen"},
               "address": _text("Địa chỉ nhận", fuzzy=True), "weight_kg": _number("Cân nặng kg, dấu chấm thập phân, ví dụ 1.5"),
               "service": _enum(["standard", "express"], "standard: thường; express: nhanh; mặc định thường"),
               "cod_amount": _money()}, ["receiver_name", "receiver_phone", "address", "weight_kg"], "shipment"),
        _tool(a, "list_shipments", "read", "Các đơn đã gửi", returns="shipments[]"),
        _tool(a, "cancel_shipment", "write", "Huỷ đơn chưa lấy hàng",
              {"shipment_id": _id("ID đơn, lấy từ courier.list_shipments", "courier.shipments")}, ["shipment_id"]),
    ]))
    a = "court_booking"
    apps.append(_app(a, "Đặt sân thể thao", "health", "Đặt sân cầu lông, bóng đá mini, tennis, pickleball theo giờ", [
        _tool(a, "find_courts", "read", "Tìm sân theo môn và khu vực",
              {"sport": _enum(["badminton", "football", "tennis", "pickleball"], "badminton: cầu lông; football: bóng đá mini; tennis; pickleball"),
               "near": _text("Khu vực hoặc tên sân")}, ["sport"], "courts[]"),
        _tool(a, "free_slots", "read", "Khung giờ còn trống của một sân trong ngày",
              {"court_id": _id("ID sân, lấy từ court_booking.find_courts", "court_booking.courts"), "date": _date()}, ["court_id", "date"], "slots[]"),
        _tool(a, "book", "write", "Đặt sân từ giờ bắt đầu, theo số giờ",
              {"court_id": _id("ID sân, lấy từ court_booking.find_courts", "court_booking.courts"), "start": _dt(), "hours": _int("Số giờ, ví dụ 2")},
              ["court_id", "start", "hours"], "booking"),
        _tool(a, "my_bookings", "read", "Sân đã đặt", returns="bookings[]"),
        _tool(a, "cancel_booking", "write", "Huỷ đặt sân",
              {"booking_id": _id("ID lượt đặt, lấy từ court_booking.my_bookings", "court_booking.bookings")}, ["booking_id"]),
    ]))
    a = "vehicle_care"
    stypes = _enum(["oil_change", "tyre", "battery", "maintenance", "wash"],
                   "oil_change: thay nhớt; tyre: lốp/vỏ xe; battery: bình ắc quy; maintenance: bảo dưỡng định kỳ; wash: rửa xe")
    apps.append(_app(a, "Bảo dưỡng xe", "mobility", "Sổ bảo dưỡng xe máy, ô tô và đặt lịch ở garage", [
        _tool(a, "list_vehicles", "read", "Các xe của tôi", returns="vehicles[]"),
        _tool(a, "log_service", "write", "Ghi một lần bảo dưỡng",
              {"vehicle_id": _id("ID xe, lấy từ vehicle_care.list_vehicles", "vehicle_care.vehicles"), "type": stypes,
               "odometer_km": _int("Số km trên đồng hồ, số nguyên, ví dụ 12500"), "cost": _money(),
               "date": {**_date(), "description": "YYYY-MM-DD; bỏ trống là hôm nay"}}, ["vehicle_id", "type"], "service"),
        _tool(a, "service_history", "read", "Lịch sử bảo dưỡng của một xe, lọc theo loại",
              {"vehicle_id": _id("ID xe, lấy từ vehicle_care.list_vehicles", "vehicle_care.vehicles"), "type": stypes}, ["vehicle_id"], "services[]"),
        _tool(a, "book_service", "write", "Đặt lịch ở garage",
              {"vehicle_id": _id("ID xe, lấy từ vehicle_care.list_vehicles", "vehicle_care.vehicles"), "type": stypes, "time": _dt()},
              ["vehicle_id", "type", "time"], "appointment"),
    ]))
    a = "video_streaming"
    apps.append(_app(a, "Xem phim trực tuyến", "media", "Tìm và phát phim lẻ, phim bộ; xem tiếp; danh sách xem sau", [
        _tool(a, "search", "read", "Tìm phim theo tên hoặc thể loại",
              {"query": _text("Tên phim hoặc thể loại"), "kind": _enum(["movie", "series"], "movie: phim lẻ; series: phim bộ")}, [], "titles[]"),
        _tool(a, "continue_watching", "read", "Các phim đang xem dở", returns="progress[]"),
        _tool(a, "play", "write", "Phát một phim; phim bộ thì chọn tập",
              {"title_id": _id("ID phim, lấy từ video_streaming.search hoặc continue_watching", "video_streaming.titles"),
               "episode": _int("Tập, chỉ cho phim bộ, mặc định tập 1")}, ["title_id"], "now_playing"),
        _tool(a, "add_to_watchlist", "write", "Thêm vào danh sách xem sau",
              {"title_id": _id("ID phim, lấy từ video_streaming.search", "video_streaming.titles")}, ["title_id"]),
    ]))
    a = "parental_control"
    apps.append(_app(a, "Quản lý thiết bị của con", "personal", "Thời gian dùng máy, tạm ngắt mạng, chặn ứng dụng trên thiết bị của con", [
        _tool(a, "list_devices", "read", "Thiết bị của các con", returns="devices[]"),
        _tool(a, "get_usage", "read", "Thời gian dùng một thiết bị trong ngày",
              {"device_id": _id("ID thiết bị, lấy từ parental_control.list_devices", "parental_control.devices"), "date": _date()},
              ["device_id", "date"], "usage[]"),
        _tool(a, "set_daily_limit", "write", "Giới hạn thời gian dùng mỗi ngày",
              {"device_id": _id("ID thiết bị, lấy từ parental_control.list_devices", "parental_control.devices"), "minutes": _int("Số phút mỗi ngày, ví dụ 120")},
              ["device_id", "minutes"]),
        _tool(a, "pause_internet", "write", "Tạm ngắt mạng thiết bị trong một số phút",
              {"device_id": _id("ID thiết bị, lấy từ parental_control.list_devices", "parental_control.devices"), "minutes": _int("Số phút, ví dụ 30")},
              ["device_id", "minutes"]),
        _tool(a, "block_app", "write", "Chặn một ứng dụng",
              {"device_id": _id("ID thiết bị, lấy từ parental_control.list_devices", "parental_control.devices"),
               "app_name": _text("Tên ứng dụng, ví dụ TikTok")}, ["device_id", "app_name"]),
    ]))
    return apps


INVENTED_APPS = [a["id"] for a in invented_catalog()["apps"]]


def invented_modules() -> list[Path]:
    """The app modules and the helper modules they import (files starting with "_")."""
    return sorted(INVENTED_DIR.glob("_*.py")) + [INVENTED_DIR / f"{a}.py" for a in INVENTED_APPS]
