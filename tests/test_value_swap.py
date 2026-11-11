"""Round 24, rank 3: value-swapped training requests (lifemate/synth/value_swap.py, scripts/make_value_swap.py).
Unit tests use invented data; the last test runs on the organiser train split when LIFEMATE_DATA_ROOT is set."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

from conftest import DATA_ROOT, needs_data

from lifemate.synth.value_swap import (
    field_values,
    has_word,
    plan_swaps,
    shape,
    swap_all,
    swap_text,
    swapped_copy,
    value_pool,
)

ROOT = Path(__file__).resolve().parents[1]


def _state(contact="Bác Tư", relation="hàng xóm", note="Đi chợ Tết"):
    return {"_meta": {"tools": ["contacts.search"], "question_id": "q1"},
            "contacts": {"contacts": [{"id": "c_07", "name": contact, "relation": relation, "phone": "0901"}]},
            "notes": {"notes": [{"id": "note_02", "title": note, "content": "mua mứt"}]},
            "smart_home": {"devices": [{"id": "light_kitchen", "name": "Đèn bếp"}]}}


def _sample(text="Nhắn Bác Tư là mai chị qua nhé."):
    return {"id": "q1", "audio": "audio/q1.wav", "audio_text": text, "history": [],
            "label": {"tool_calls": [{"name": "contacts.search", "arguments": {"query": "Bác Tư"}}],
                      "tool_results": [{"ok": True, "contacts": [{"id": "c_07", "name": "Bác Tư"}]}]}}


def test_swap_text_keeps_case_form_and_whole_words():
    assert swap_text("Bác Tư nói, bác tư cười, Bác Tưởng đi", "Bác Tư", "Chú Bảy") == \
        "Chú Bảy nói, chú bảy cười, Bác Tưởng đi"
    assert has_word("gọi BÁC TƯ", "bác tư") and not has_word("bác tưởng", "bác tư")


def test_field_values_kinds_and_shape():
    kinds = dict(field_values(_state()))
    assert kinds[("contacts", "contacts", "name", "hàng xóm")] == "Bác Tư"
    assert ("smart_home", "devices", "name", "") not in kinds  # devices are never swapped
    assert shape("Bác Tư") == shape("Chú Bảy") != shape("Anna Lee")


def test_plan_swaps_takes_a_heard_name_of_the_same_kind():
    pool = value_pool([_state("Chú Bảy"), _state("Cô Ba", relation="cô giáo"), _state("Anna Lee")])
    tr = {"final_nbest": ["Nhắn bác tư là mai chị qua nhé."], "history": {}}
    pairs = plan_swaps(_sample(), _state(), tr, pool, random.Random(0))
    assert pairs == [("Bác Tư", "Chú Bảy")]  # same relation and shape; the note is not said
    misheard = {"final_nbest": ["Nhắn bác từ là mai chị qua nhé."], "history": {}}
    assert plan_swaps(_sample(), _state(), misheard, pool, random.Random(0)) == []


def test_swapped_copy_changes_every_place_but_ids_and_meta():
    tr = {"id": "q1", "final_nbest": ["Nhắn bác tư là mai chị qua nhé.", "Nhắn bác từ là mai chị qua nhé."],
          "history": {}, "seconds": 1.0}
    sample, state, new_tr = swapped_copy(_sample(), _state(), tr, [("Bác Tư", "Chú Bảy")])
    assert sample["audio_text"] == "Nhắn Chú Bảy là mai chị qua nhé." and sample["audio"] == "audio/q1.wav"
    assert sample["label"]["tool_calls"][0]["arguments"]["query"] == "Chú Bảy"
    assert state["contacts"]["contacts"][0] == {"id": "c_07", "name": "Chú Bảy", "relation": "hàng xóm",
                                                "phone": "0901"}
    assert state["_meta"] == _state()["_meta"]
    assert new_tr["final_nbest"] == ["Nhắn chú bảy là mai chị qua nhé.", "Nhắn bác từ là mai chị qua nhé."]
    assert new_tr["id"] == "q1" and swap_all({"id": "Bác Tư"}, [("Bác Tư", "X")]) == {"id": "Bác Tư"}


@needs_data
def test_make_value_swap_on_train(tmp_path):
    ids = tmp_path / "ids.txt"
    fit = (ROOT / "eval/splits/train_fit_seen.txt").read_text().split()[:300]
    ids.write_text("\n".join(fit))
    out = tmp_path / "synth"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_value_swap.py"), "--base", f"{DATA_ROOT}/train",
                    "--ids", str(ids), "--reference", "--worlds", "0,1", "--copies", "1", "--out", str(out),
                    "--merged-cache", str(tmp_path / "cache.jsonl")], check=True, cwd=ROOT,
                   env={**os.environ, "PYTHONHASHSEED": "0"})
    from lifemate.io.dataset import Split
    from lifemate.io.zaic import load_zaic_tools
    for name in ("grpoval_w00", "grpoval_w01"):
        split = Split.load(out / name)
        assert split.samples and all(s["source_id"] in fit for s in split.samples)
        rows = {json.loads(x)["id"] for x in (out / name / "transcripts.jsonl").read_text().splitlines()}
        assert rows == {s["id"] for s in split.samples}
        zaic = load_zaic_tools(split.split_dir, split.name)
        for s in split.samples[:40]:
            env = zaic.tool_env(s["id"])
            for call, result in zip(s["label"]["tool_calls"], s["label"]["tool_results"]):
                if call["name"] != "sys.ask_missing_info":
                    assert env.call(call["name"], call.get("arguments") or {}) == result
