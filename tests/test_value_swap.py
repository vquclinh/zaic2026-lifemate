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
    call_values,
    field_values,
    good_arg,
    has_word,
    plan_swaps,
    shape,
    signature,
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


def _reminder(text="Nhắc tôi tưới cây lúc tám giờ tối nha.", content="tưới cây"):
    return {"id": "q2", "audio": "audio/q2.wav", "audio_text": text, "history": [],
            "label": {"tool_calls": [{"name": "reminders.create",
                                      "arguments": {"content": content, "time": "2026-03-02T20:00:00+07:00"}}],
                      "tool_results": [{"ok": True, "reminder": {"id": "rem_05", "content": content}}]}}


def test_free_text_arguments_swap_only_with_args_kinds():
    state = {"_meta": {"tools": ["reminders.create"], "question_id": "q2"}, "reminders": {"reminders": []}}
    assert dict(call_values(_reminder())) == {("arg", "reminders.create", "content", ""): "tưới cây"}
    assert good_arg("tưới cây") and not good_arg("nhà") and not good_arg("Kuala Lumpur")
    pool = value_pool([], [_reminder(content="mua sữa"), _reminder(content="Mua sữa"), _reminder(content="mua rau"), _reminder(content="đi bơi lội")])
    tr = {"final_nbest": ["nhắc tôi tưới cây lúc tám giờ tối nha"], "history": {}}
    assert plan_swaps(_reminder(), state, tr, pool, random.Random(0)) == []  # names only by default
    assert plan_swaps(_reminder(), state, tr, pool, random.Random(0), kinds="args") == [("tưới cây", "mua sữa")]
    twice = {"final_nbest": ["tưới cây xong rồi nhắc tôi tưới cây nha"], "history": {}}
    assert plan_swaps(_reminder(), state, twice, pool, random.Random(0), kinds="args") == []  # said twice
    assert shape("Minh") == shape("Lucas") and shape("Minh", True) != shape("Lucas", True)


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
    subprocess.run([sys.executable, str(ROOT / "scripts/make_value_swap.py"), "--base", f"{DATA_ROOT}/train",
                    "--ids", str(ids), "--reference", "--worlds", "2", "--copies", "1", "--out", str(out),
                    "--prefix", "grpoval3", "--id-tag", "t", "--kinds", "args", "--drop", "0.5", "--distract", "0.35",
                    "--shuffle", "0.5"], check=True, cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": "0"})
    for name in ("grpoval_w00", "grpoval_w01", "grpoval3_w02"):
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


@needs_data
def test_measuring_copies_use_names_no_training_request_has(tmp_path):
    out = tmp_path / "m"
    run = [sys.executable, str(ROOT / "scripts/make_value_swap.py"), "--base", f"{DATA_ROOT}/train", "--reference",
           "--worlds", "0", "--copies", "2", "--out", str(out), "--prefix", "devswap", "--id-tag", "m", "--kinds",
           "both", "--measure"]
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    fit = ROOT / "eval/splits/train_fit_seen.txt"
    assert subprocess.run([*run, "--ids", str(fit)], cwd=ROOT, env=env, capture_output=True, check=False).returncode != 0
    subprocess.run([*run, "--ids", str(ROOT / "eval/splits/train_dev.txt")], check=True, cwd=ROOT, env=env)
    from lifemate.io.dataset import Split
    from lifemate.synth.augment import Base
    split = Split.load(out / "devswap_w00")
    dev = set((ROOT / "eval/splits/train_dev.txt").read_text().split())
    assert len(split.samples) >= 40 and all(s["source_id"] in dev for s in split.samples)
    ids = fit.read_text().split()
    train = Base.load(f"{DATA_ROOT}/train", ids)
    known = {v.lower() for vals in value_pool((train.states[i] for i in ids if i in train.states),
                                              train.samples(ids)).values() for v in vals}
    for s in split.samples:  # every new name is one that no training request has, and it is in the transcript
        pairs = s["synth"]["pairs"]
        assert pairs and not any(new.lower() in known for _, new in pairs), (s["id"], pairs)
        assert all(has_word(s["audio_text"], new) for _, new in pairs), s["id"]


@needs_data
def test_state_only_copies_keep_the_transcripts_and_replay(tmp_path):
    ids = tmp_path / "ids.txt"
    fit = (ROOT / "eval/splits/train_fit_seen.txt").read_text().split()[:200]
    ids.write_text("\n".join(fit))
    out = tmp_path / "synth"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_value_swap.py"), "--base", f"{DATA_ROOT}/train",
                    "--ids", str(ids), "--reference", "--worlds", "0,3", "--copies", "2", "--out", str(out),
                    "--prefix", "grpoval4", "--id-tag", "n", "--kinds", "none", "--drop", "0.5", "--distract", "0.35",
                    "--shuffle", "0.5"], check=True, cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": "0"})
    from lifemate.io.dataset import Split
    from lifemate.io.zaic import load_zaic_tools
    from lifemate.synth.augment import Base
    base = Base.load(f"{DATA_ROOT}/train", fit)
    for name in ("grpoval4_w00", "grpoval4_w03"):
        split = Split.load(out / name)
        assert len(split.samples) >= 100
        rows = {json.loads(x)["id"]: json.loads(x) for x in (out / name / "transcripts.jsonl").read_text().splitlines()}
        zaic = load_zaic_tools(split.split_dir, split.name)
        states = Base.load(out / name).states
        seen = set()
        for s in split.samples:
            src = next(x for x in base.samples([s["source_id"]]))
            assert rows[s["id"]]["final_nbest"][0] == src["audio_text"] and "value_swap" not in s["synth"]["ops"]
            sig = signature(s, states[s["id"]])
            if name.endswith("w00"):  # world 0: a copy always changes something, and never repeats
                assert s["synth"]["ops"] and (s["source_id"], sig) not in seen
            seen.add((s["source_id"], sig))
        for s in split.samples[:40]:
            env = zaic.tool_env(s["id"])
            for call, result in zip(s["label"]["tool_calls"], s["label"]["tool_results"]):
                if call["name"] != "sys.ask_missing_info":
                    assert env.call(call["name"], call.get("arguments") or {}) == result
