from conftest import needs_data

from lifemate.io.dataset import user_turns
from lifemate.prompt import PromptBuilder
from lifemate.prompt.calendar import calendar_rows


def test_calendar_starts_today():
    rows = calendar_rows("2026-11-28T07:10:00+07:00")
    assert "2026-11-28" in rows[0] and len(rows) >= 7


def _chars(messages):
    return sum(len(m["content"]) for m in messages)


@needs_data
def test_build_and_budget(train):
    split, catalog, _ = train
    builder = PromptBuilder(catalog)
    s = max(split.samples, key=lambda s: len(s.get("history") or []))
    hist = {t.index: t.reference for t in user_turns(s) if not t.is_final}
    full = builder.build(s, hist, [s["audio_text"]] * 3).messages()
    assert full[0]["role"] == "system" and full[1]["role"] == "user"
    assert s["audio_text"] in full[1]["content"]
    for app in s["context"]["installed_apps"]:
        assert f"{app}." in full[0]["content"]
    budget = _chars(full) // 2
    conv, trim = builder.build_within_budget(s, hist, [s["audio_text"]] * 3, _chars, budget)
    assert _chars(conv.messages()) < _chars(full)
    assert trim.short_apps or trim.shrink_before or trim.nbest == 1
