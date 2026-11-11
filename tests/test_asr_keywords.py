"""eval/asr_keywords.py: argument-word errors of the recogniser (invented requests)."""
from __future__ import annotations

from eval.asr_keywords import argument_words, main_app, measure, report


def _sample():
    return {"id": "x1", "audio_text": "Nhắn cho chị Lan là tối nay họp lớp nhé.",
            "label": {"tool_calls": [{"name": "contacts.search", "arguments": {"query": "chị Lan"}},
                                     {"name": "sms.send", "arguments": {"contact_id": "c_3",
                                                                        "content": "Tối nay họp lớp nhé"}}]}}


def test_argument_words_take_every_string_argument():
    assert argument_words(_sample()["label"]["tool_calls"]) >= {"chị", "lan", "tối", "nay", "họp", "lớp", "nhé"}


def test_main_app_is_the_last_non_sys_call():
    calls = _sample()["label"]["tool_calls"] + [{"name": "sys.ask_missing_info", "arguments": {}}]
    assert main_app(calls) == "sms" and main_app([]) == "-"


def test_an_error_on_an_argument_word_counts_and_one_elsewhere_does_not():
    on_arg = measure(_sample(), "Nhắn cho chị Lam là tối nay họp lớp nhé.")
    assert (on_arg["errors"], on_arg["arg_errors"], on_arg["groups"]["name"]) == (1, 1, 1)
    off_arg = measure(_sample(), "Nhắn giùm chị Lan là tối nay họp lớp nhé.")
    assert (off_arg["errors"], off_arg["arg_errors"]) == (1, 0)
    text = report({"a": on_arg, "b": off_arg}, {"a": "sms", "b": "sms"}, {"a": True, "b": False})
    assert "requests with an exact-argument-word error 1 (50.0%)" in text
    assert "100.0% of the 1 requests with an exact-argument-word error, 0.0% of the 1 without" in text


def test_fuzzy_arguments_are_left_out_of_the_exact_words():
    fuzzy_of = lambda name: {"content"} if name == "sms.send" else set()
    calls = _sample()["label"]["tool_calls"]
    assert "lớp" in argument_words(calls) and "lớp" not in argument_words(calls, fuzzy_of)
    in_content = measure(_sample(), "Nhắn cho chị Lan là tối nay họp lốp nhé.", fuzzy_of)
    assert (in_content["arg_errors"], in_content["exact_errors"]) == (1, 0)
    in_query = measure(_sample(), "Nhắn cho chị Lam là tối nay họp lớp nhé.", fuzzy_of)
    assert (in_query["arg_errors"], in_query["exact_errors"]) == (1, 1)


def test_cache_table_reads_only_transcript_caches_and_counts_request_kinds(tmp_path):
    import json

    from eval.asr_cache_table import read_cache, row_of, table
    good, other = tmp_path / "asr_a.jsonl", tmp_path / "asr_scores.jsonl"
    good.write_text(json.dumps({"id": "x1", "final_nbest": ["Nhắn cho chị Lam là tối nay họp lớp nhé."]}) + "\n")
    other.write_text(json.dumps({"id": "x1", "score": 1.0}) + "\n")
    assert read_cache(other) is None and read_cache(good) == {"x1": "Nhắn cho chị Lam là tối nay họp lớp nhé."}
    fuzzy_of = lambda name: {"content"} if name == "sms.send" else set()
    row = row_of({"x1": _sample()}, read_cache(good), fuzzy_of)
    assert (row["requests"], row["exact"], row["fuzzy"], row["other"], row["clean"]) == (1, 1, 0, 0, 0)
    assert "| asr_a | 1 |" in table([("asr_a", row)])
