"""Notebook 04 tools: the extended bias list, key-term recall of the ASR benchmark and the error breakdown."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from asr_benchmark import arg_recall, spoken_args  # noqa: E402
from error_types import groups, kind  # noqa: E402

from lifemate.asr.biasing import bias_terms, bias_text, proper_phrases  # noqa: E402

SAMPLE = {
    "audio_text": "Nhắn cho Sếp Dũng là tôi tới Đà Nẵng rồi.",
    "context": {"user_profile": {"name": "Minh", "city": "Đà Nẵng",
                                 "home_address": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng"}},
    "history": [{"role": "user", "text": "..."},
                {"role": "assistant", "text": "Đã gửi tin cho Sếp Dũng.",
                 "tool_calls": [{"name": "contacts.search", "arguments": {"query": "Dũng"}}],
                 "tool_results": [{"contacts": [{"name": "Sếp Dũng", "id": "c_1"}]}]}],
    "label": {"tool_calls": [{"name": "sms.send", "arguments": {"contact_id": "c_1", "text": "tôi tới Đà Nẵng rồi"}}]},
}


def test_proper_phrases_skip_sentence_start():
    assert proper_phrases("Đã gửi tin cho Sếp Dũng. Có Pizza Nhà Làm, giá 50k.") == ["Sếp Dũng", "Pizza Nhà Làm"]


def test_default_bias_unchanged_and_extended_adds_places():
    assert bias_terms(SAMPLE) == ["Sếp Dũng", "Minh"]
    extended = bias_terms(SAMPLE, 30, extended=True)
    assert extended[:2] == ["Sếp Dũng", "Minh"] and "Hải Châu" in extended and "88 Nguyễn Văn Linh" in extended
    assert extended.count("Đà Nẵng") == 1
    assert len(bias_text(SAMPLE, 30, extended=True)) <= 260


def test_key_terms_and_recall():
    terms = spoken_args(SAMPLE)
    assert "tôi tới đà nẵng rồi" in terms and "sếp dũng" in terms
    rows = [{"hyps": ["nhắn cho sếp dũng là tôi tới đà nẵng rồi"], "spoken_args": terms}]
    assert arg_recall(rows)["arg_recall"] == 1.0
    rows = [{"hyps": ["nhắn cho sép dũng", "nhắn cho sếp dũng là tôi tới đà nẵng rồi"], "spoken_args": terms}]
    assert arg_recall(rows)["arg_recall"] < 1.0 and arg_recall(rows)["arg_recall_any"] == 1.0


def test_error_groups():
    s = dict(SAMPLE, id="x", synth={"template": "sms_send", "apps": ["sms"]})
    assert kind(s) == "act"
    g = groups([{"id": "x", "score": 0.0, "category": "wrong_args"}], {"x": s})
    assert set(g) == {"kind", "gold calls", "category", "app", "template"}
