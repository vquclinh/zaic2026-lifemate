"""lunar_calendar (invented for synthetic data): Vietnamese lunar calendar conversions (UTC+7, computed in _lunar.py),
so the app needs no state.
State: {}."""
from __future__ import annotations

from datetime import date as _date

from ._lunar import to_lunar, to_solar, year_name, day_name
from .base import App, read


class LunarCalendar(App):
    name = "lunar_calendar"

    @read
    def solar_to_lunar(self, date=None, **_):
        d = _date.fromisoformat(str(date)[:10])
        lday, lmonth, lyear, leap = to_lunar(d)
        return {"ok": True, "date": d.isoformat(), "lunar": {"day": lday, "month": lmonth, "year": lyear, "leap_month": leap,
                                                             "year_name": year_name(lyear), "day_name": day_name(d)}}

    @read
    def lunar_to_solar(self, day=None, month=None, year=None, leap_month=None, **_):
        if year is None:
            now = str(getattr(self.session, "now", "") or "")[:10]
            year = to_lunar(_date.fromisoformat(now))[2] if now else None
        if not isinstance(year, int) or not 1 <= (day or 0) <= 30 or not 1 <= (month or 0) <= 12:
            return self.noop("ngày, tháng hoặc năm âm lịch không hợp lệ")
        d = to_solar(day, month, year, bool(leap_month))
        if d is None or to_lunar(d)[:2] != (day, month):
            return self.noop(f"không có ngày {day}/{month}{' nhuận' if leap_month else ''} âm lịch năm {year}")
        return {"ok": True, "date": d.isoformat(), "weekday": ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"][d.weekday()],
                "lunar": {"day": day, "month": month, "year": year, "leap_month": bool(leap_month), "year_name": year_name(year)}}
