import copy

from conftest import needs_data

from lifemate.io.catalog import ASK_TOOL
from lifemate.scoring.evaluate import evaluate


@needs_data
def test_categories(train):
    split, catalog, _ = train
    empty = next(s for s in split.samples if not s["label"]["tool_calls"])
    multi = next(s for s in split.samples if len(s["label"]["tool_calls"]) >= 2
                 and not any(c["name"] == ASK_TOOL for c in s["label"]["tool_calls"]))
    dt = next(s for s in split.samples for c in s["label"]["tool_calls"]
              if c["name"] == "reminders.create" and "time" in c["arguments"])
    wrong_dt = copy.deepcopy(dt["label"]["tool_calls"])
    for c in wrong_dt:
        if c["name"] == "reminders.create":
            c["arguments"]["time"] = "2030-01-01T00:00:00+07:00"
    lines = [
        {"id": empty["id"], "tool_calls": multi["label"]["tool_calls"][:1]},
        {"id": multi["id"], "tool_calls": []},
        {"id": dt["id"], "tool_calls": wrong_dt},
    ]
    rows = {r["id"]: r for r in evaluate(split, lines, [empty["id"], multi["id"], dt["id"]])["rows"]}
    assert rows[empty["id"]]["category"] in ("acted_on_empty",)
    assert rows[multi["id"]]["category"] == "no_action"
    assert rows[dt["id"]]["category"] == "wrong_args" and rows[dt["id"]]["subtype"] == "datetime"
