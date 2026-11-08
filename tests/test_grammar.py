import json

import pytest
from conftest import needs_data

from lifemate.llm.grammar import DATE, DATETIME, TIME, action_schema
from lifemate.prompt.builder import action_text

xgr = pytest.importorskip("xgrammar")
from xgrammar.testing import _is_grammar_accept_string as accepts  # noqa: E402


def _grammar(schema):
    return xgr.Grammar.from_json_schema(json.dumps(schema), any_whitespace=False)


def test_patterns_match_gold_shapes():
    import re
    assert re.match(DATETIME, "2026-11-16T17:00:00+07:00") and not re.match(DATETIME, "2026-11-16T17:00+07:00")
    assert re.match(DATE, "2026-02-28") and not re.match(DATE, "2026-13-01")
    assert re.match(TIME, "19:00") and not re.match(TIME, "19:00:00")


@needs_data
def test_gold_actions_accepted_and_order_enforced(train):
    split, catalog, _ = train
    cache = {}
    for s in split.samples[:300]:
        schema = action_schema(catalog, s["context"]["installed_apps"])
        key = json.dumps(sorted(s["context"]["installed_apps"]))
        grammar = cache.setdefault(key, _grammar(schema))
        for call in s["label"]["tool_calls"]:
            args = catalog.order_arguments(call["name"], call["arguments"])
            assert accepts(grammar, action_text(call["name"], args)), call
        assert accepts(grammar, action_text("stop", {}))
    call = next(c for s in split.samples for c in s["label"]["tool_calls"] if len(c["arguments"]) >= 2)
    s = next(s for s in split.samples if call in s["label"]["tool_calls"])
    grammar = _grammar(action_schema(catalog, s["context"]["installed_apps"]))
    reordered = dict(reversed(list(catalog.order_arguments(call["name"], call["arguments"]).items())))
    assert not accepts(grammar, action_text(call["name"], reordered))
    assert not accepts(grammar, action_text("not.installed", {}))


@needs_data
def test_public_catalog_compiles(public):
    split, catalog, _ = public
    for s in split.samples[:50]:
        _grammar(action_schema(catalog, s["context"]["installed_apps"], thought=200))


def test_optional_thought_comes_first():
    """Round 16: with grammar.thought the field is optional and, when present, first (action_text's order)."""
    from lifemate.io.catalog import Catalog
    catalog = Catalog({"apps": [{"id": "sms", "tools": [
        {"name": "sms.send", "kind": "write", "returns": "",
         "parameters": {"type": "object", "properties": {"phone": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["phone", "content"]}}]}]})
    grammar = _grammar(action_schema(catalog, {"sms": {"tools": ["sms.send"]}}, thought=240))
    call = {"phone": "0901234567", "content": "Em tới rồi"}
    assert accepts(grammar, action_text("sms.send", call))
    assert accepts(grammar, action_text("sms.send", call, "Request says send to this number; nothing is missing."))
    assert accepts(grammar, action_text("stop", {}, "Balance 412000 >= 349000, so no cancel is needed."))
    assert accepts(grammar, action_text("local.time", {"base": "now", "add_minutes": 30}, "Alarm in 30 minutes."))
    assert not accepts(grammar, json.dumps({"name": "sms.send", "arguments": call, "thought": "late"},
                                           ensure_ascii=False))
    assert not accepts(grammar, action_text("sms.send", call, "x" * 241))
    assert not accepts(grammar, json.dumps({"thought": "", "name": "stop", "arguments": {}}))
