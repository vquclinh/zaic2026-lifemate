"""Calendar table computed in code, so the model looks dates up instead of calculating them."""
from __future__ import annotations

from datetime import date, datetime, timedelta

WEEKDAYS_VI = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def weekday_vi(d: date) -> str:
    return WEEKDAYS_VI[d.weekday()]


def calendar_rows(current_time: str) -> list[str]:
    """From today to the Sunday of next week (at most 14 rows)."""
    today = parse_iso(current_time).date()
    end = today + timedelta(days=(6 - today.weekday()) + 7)
    this_week_end = today + timedelta(days=6 - today.weekday())
    rows = []
    d = today
    while d <= end:
        marks = []
        delta = (d - today).days
        if delta == 0:
            marks.append("hôm nay")
        elif delta == 1:
            marks.append("mai")
        elif delta == 2:
            marks.append("mốt")
        marks.append("tuần này" if d <= this_week_end else "tuần sau")
        rows.append(f"{d.isoformat()} {weekday_vi(d)} ({', '.join(marks)})")
        d += timedelta(days=1)
    return rows


def render_now(current_time: str, timezone: str | None) -> str:
    dt = parse_iso(current_time)
    offset = dt.strftime("%z")
    offset = f"{offset[:3]}:{offset[3:]}" if offset else ""
    tz = f", {timezone}" if timezone else ""
    return f"{weekday_vi(dt.date())} {dt.strftime('%Y-%m-%d %H:%M')} ({offset}{tz}); full ISO: {current_time}"
