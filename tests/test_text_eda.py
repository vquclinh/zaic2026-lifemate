"""scripts/text_eda.py on invented requests (no organiser data needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from text_eda import compare, label_features, load_set, request_of_prompt, text_features

KINDS = {"notes.create": "write", "notes.list": "read", "lamp.turn_on": "write"}
LONG = "Ờ, nếu tối nay rảnh thì ghi chú mua sữa, à không, mua bánh, rồi bật đèn phòng khách lúc bảy giờ nhé."


def test_text_and_label_features():
    f = text_features(LONG)
    assert f["words"] > 15 and f["condition"] and f["correction"] and f["filler"] and f["times"] >= 2
    assert text_features("Bật đèn.")["condition"] == 0
    lab = label_features([{"name": "notes.list"}, {"name": "notes.create"}, {"name": "lamp.turn_on"}], KINDS)
    assert (lab["calls"], lab["reads"], lab["writes"], lab["apps"], lab["shape"]) == (3, 1, 2, 2, "2 apps")
    assert label_features([{"name": "sys.ask_missing_info"}], KINDS)["shape"] == "ask only"


def test_request_is_read_back_from_a_prompt():
    user = ("# History (oldest first)\n(no earlier turns)\n\n# Final request\n(speech recognition hypotheses, most "
            "likely first)\n1. bật đèn phòng khách\n2. bật đèn phòng khác")
    assert request_of_prompt([{"role": "system", "content": "x"}, {"role": "user", "content": user}]) == \
        ("bật đèn phòng khách", False)
    user = "# History (oldest first)\nTurn 1: ghi chú mua sữa\n\n# Final request\nBật đèn đó lên."
    assert request_of_prompt([{"role": "user", "content": user}]) == ("Bật đèn đó lên.", True)
    assert request_of_prompt([{"role": "user", "content": "no request here"}]) is None


def test_sets_of_every_row_kind_and_the_comparison(tmp_path):
    split = tmp_path / "split.jsonl"
    split.write_text("\n".join(json.dumps({"id": f"a{i}", "audio_text": LONG, "history": [{}],
                                           "label": {"tool_calls": [{"name": "notes.create"}, {"name": "lamp.turn_on"}]}},
                                          ensure_ascii=False) for i in range(12)), encoding="utf-8")
    sft = tmp_path / "sft.jsonl"
    prompt = "# History (oldest first)\n(no earlier turns)\n\n# Final request\n"
    rows = []
    for i in range(12):
        for kind, text in (("asr", "bật đèn"), ("reference", "Bật đèn.")):
            rows.append({"id": f"s{i}", "transcripts": kind, "calls": [{"name": "lamp.turn_on"}],
                         "messages": [{"role": "user", "content": prompt + text}]})
    sft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cache, answers = tmp_path / "cache.jsonl", tmp_path / "answers.jsonl"
    cache.write_text(json.dumps({"id": "p1", "final_nbest": [LONG], "history": {}}, ensure_ascii=False), encoding="utf-8")
    answers.write_text(json.dumps({"id": "p1", "tool_calls": [{"name": "notes.list"}]}), encoding="utf-8")
    real, new = load_set([str(split)], None, KINDS), load_set([str(sft)], None, KINDS)
    assert len(real) == 12 and len(new) == 12 and new[0]["text"] == "Bật đèn." and real[0]["history"] == 1
    cached = load_set([str(cache)], str(answers), KINDS)
    assert cached[0]["shape"] == "reads only" and cached[0]["words"] == real[0]["words"]
    text = compare(real, new)
    line = lambda key: next(x for x in text.splitlines() if x.startswith(f"| {key} |"))
    assert "DIFFERENT" in line("words") and "DIFFERENT" in line("two_apps") and "DIFFERENT" not in line("ask")
    assert "bật đèn" not in text.lower()   # the report never shows request text
