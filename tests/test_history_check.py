"""eval/history_check.py: history turns as requests, the replay environment and the difference kinds. Invented data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from history_check import (ReplayEnv, first_difference, history_turns, pseudo_sample,  # noqa: E402
                           pseudo_transcripts, report)

from lifemate.asr import Transcripts  # noqa: E402
from lifemate.io.catalog import Catalog  # noqa: E402

CAT_JSON = {"apps": [
    {"id": "notes", "tools": [
        {"name": "notes.search", "kind": "read", "description": "", "returns": "",
         "parameters": {"type": "object", "required": [], "properties": {
             "query": {"type": "string", "x-match": "fuzzy"}}}},
        {"name": "notes.create", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "required": ["title"], "properties": {"title": {"type": "string"}}}}]}]}
CAT = Catalog(CAT_JSON)


class FakeTools:
    """The two zaic_tools functions ReplayEnv uses: an unknown tool or a missing required key is an error."""

    @staticmethod
    def catalog_tools(catalog):
        return {t["name"]: t for a in catalog["apps"] for t in a["tools"]}

    @staticmethod
    def schema_error(name, arguments, tools, allowed=None):
        if name not in tools and name != "sys.ask_missing_info":
            return "unknown tool"
        if allowed is not None and name not in allowed:
            return "not installed"
        need = (tools.get(name) or {}).get("parameters", {}).get("required", [])
        missing = [k for k in need if k not in arguments]
        return f"missing {missing}" if missing else None


SAMPLE = {"id": "s1", "context": {"current_time": "2026-12-08T10:00:00+07:00",
                                  "installed_apps": {"notes": {"tools": ["notes.search", "notes.create"]}}},
          "history": [{"role": "user", "audio": "a/u0.wav", "audio_text": "tìm ghi chú đi chợ"},
                      {"role": "assistant", "text": "Dạ.", "tool_calls": [{"name": "notes.search",
                                                                          "arguments": {"query": "đi chợ"}}],
                       "tool_results": [{"ok": True, "notes": [{"id": "n_1", "title": "Đi chợ"}]}]},
                      {"role": "user", "audio": "a/u2.wav", "audio_text": "cảm ơn em"},
                      {"role": "assistant", "text": "Dạ không có gì."}],
          "audio": "a/final.wav"}


def test_history_turns_and_pseudo_sample():
    turns = history_turns(SAMPLE)
    assert [(t["user"], t["assistant"], len(t["calls"])) for t in turns] == [(0, 1, 1), (2, 3, 0)]
    second = pseudo_sample(SAMPLE, turns[1])
    assert second["id"] == "s1#h3" and len(second["history"]) == 2 and second["label"] == {"tool_calls": []}
    assert second["context"] is SAMPLE["context"]
    heard = pseudo_transcripts(SAMPLE, turns[1], Transcripts(final_nbest=["x"], history={0: "tìm ghi chú", 2: "cảm ơn"}),
                               "asr")
    assert heard.final_nbest == ["cảm ơn"] and heard.history == {0: "tìm ghi chú"}
    ref = pseudo_transcripts(SAMPLE, turns[0], None, "reference")
    assert ref.final_nbest == ["tìm ghi chú đi chợ"] and ref.history == {}


def _env(turn):
    return ReplayEnv(FakeTools, CAT_JSON, CAT, SAMPLE["context"]["installed_apps"], turn["calls"], turn["results"])


def test_replay_env_returns_recorded_results():
    turn = history_turns(SAMPLE)[0]
    env = _env(turn)
    assert env.validate("notes.create", {})["ok"] is False
    out = env.call("notes.search", {"query": "đi chợ nhé"})  # fuzzy: token F1 0.8 > 0.6
    assert out["notes"][0]["id"] == "n_1" and env.marks == ["matched"]
    assert env.call("notes.search", {"query": "đi chợ"}) == {"ok": True, "done": False,
                                                            "message": "Không có dữ liệu phù hợp."}
    assert env.call("notes.create", {}) ["ok"] is False
    assert env.marks == ["matched", "neutral", "rejected"]
    assert len(env.get_tool_calls()) == 3 and env.get_state_hash() == ""


def test_replay_env_same_tool_stand_in():
    env = _env(history_turns(SAMPLE)[0])
    out = env.call("notes.search", {"query": "mua rau"})  # other words: the answer's result stands in
    assert out["notes"][0]["id"] == "n_1" and env.marks == ["same_tool"]


def test_first_difference_kinds():
    g = [{"name": "notes.search", "arguments": {"query": "đi chợ"}}]
    w = {"name": "notes.create", "arguments": {"title": "Đi chợ"}}
    ask = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "notes.create", "params": ["title"]}}
    assert first_difference(g, g, CAT, ["matched"]) == "exact"
    assert first_difference(g + [w], g, CAT, []) == "extra_call"
    assert first_difference([], g, CAT, []) == "missing_call"
    assert first_difference([w], [], CAT, []) == "acted_on_no_call_turn"
    assert first_difference([ask], [w], CAT, []) == "asked_wrongly"
    assert first_difference([w], [ask], CAT, []) == "did_not_ask"
    assert first_difference([{"name": "notes.search", "arguments": {"query": "x y z"}}], g, CAT, []) == "wrong_arguments"
    assert first_difference([w], g, CAT, []) == "wrong_tool"
    assert first_difference(g, g, CAT, ["rejected", "matched"]) == "rejected_call"


def test_report_has_counts_only():
    rows = [{"id": "s1#h1", "n_gold": 1, "gold_tools": ["notes.search"], "apps": ["notes"], "f1": 1.0, "exact": 1.0,
             "kind": "exact", "missed_tools": [], "extra_tools": [], "marks": ["matched"], "rules": [],
             "heard": "tìm ghi chú"},
            {"id": "s1#h3", "n_gold": 0, "gold_tools": [], "apps": [], "f1": 0.0, "exact": 0.0,
             "kind": "acted_on_no_call_turn", "missed_tools": [], "extra_tools": ["notes.create"],
             "marks": ["neutral"], "rules": ["produce"], "heard": "cảm ơn"}]
    text = report(rows, "t", {"notes"})
    assert "| all | 2 | 50.0 | 50.00 |" in text and "notes.create" in text and "| produce | 1 | 0.0 |" in text
    assert "tìm ghi chú" not in text and "cảm ơn" not in text
