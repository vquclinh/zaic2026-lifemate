from lifemate.agent.internal_tools import calc, run_internal, shift_time

NOW = "2026-11-28T07:10:00+07:00"


def test_calc():
    assert calc("845000 * 3 - 15000")["value"] == 2520000
    assert calc("10 / 4")["value"] == 2.5
    assert calc("max(3, 7) > 5")["value"] is True
    assert calc("__import__('os')")["ok"] is False
    assert calc("10 ** 100")["ok"] is False


def test_shift_time():
    r = shift_time(NOW, "now", add_days=1, set_time="17:00")
    assert r["datetime"] == "2026-11-29T17:00:00+07:00" and r["date"] == "2026-11-29"
    assert shift_time(NOW, "2026-11-29T08:00:00+07:00", add_hours=1)["datetime"] == "2026-11-29T09:00:00+07:00"
    assert shift_time(NOW, add_minutes=-30)["time"] == "06:40"


def test_run_internal_filters_arguments():
    assert run_internal("local.time", {"base": "now", "add_days": 2, "junk": 1}, NOW)["date"] == "2026-11-30"
    assert run_internal("local.nope", {}, NOW)["ok"] is False
