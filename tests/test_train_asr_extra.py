"""The synthetic turns of scripts/train_asr.py: the epochs walk through them without repeats."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_asr


def _data(n_real: int, n_extra: int, ratio: float):
    d = train_asr.TurnData.__new__(train_asr.TurnData)
    d.real = [("real", str(i), "") for i in range(n_real)]
    d.extra = [("tts", str(i), "") for i in range(n_extra)]
    d.n_extra = min(len(d.extra), round(ratio * len(d.real)))
    d.seed = 2026
    return d


def test_epochs_cover_the_synthetic_turns_once():
    d = _data(10, 30, 1.0)
    seen = []
    for epoch in range(3):
        d.set_epoch(epoch)
        assert d.items[:10] == d.real and len(d.items) == 20
        seen += [x[1] for x in d.items[10:]]
    assert sorted(seen, key=int) == [str(i) for i in range(30)]


def test_wraps_after_the_last_turn():
    d = _data(10, 15, 1.0)
    d.set_epoch(1)
    assert len(d.items) == 20 and len({x[1] for x in d.items[10:]}) == 10


def test_borrowed_terms_hold_a_said_name_at_the_asked_rate():
    import random

    from lifemate.asr.biasing import borrowed_terms, said
    lists = [["Cô Sáu", "Quán Gió"], ["Bác Tám"] + [f"Mục {i}" for i in range(9)]]
    rng = random.Random(3)
    label = "nhắn cho Dì Út là mai ghé Tiệm Mây nhé"
    out = [borrowed_terms(label, lists, rng, 0.25) for _ in range(4000)]
    assert all(1 <= len(t) <= 10 for t in out)
    hits = sum(said(t, label) for t in out) / len(out)
    assert 0.22 < hits < 0.28
    assert {t for terms in out for t in terms if said([t], label)} == {"Dì Út", "Tiệm Mây"}
    # a label without a proper phrase only borrows
    assert not any(said(borrowed_terms("bật đèn lên giùm", lists, rng, 1.0), "bật đèn lên giùm") for _ in range(50))


def test_hit_chance_matches_the_real_turns():
    real = [("gọi Cô Sáu đi", ["Cô Sáu", "Bác Tám"]), ("mở nhạc", ["Cô Sáu"]), ("tắt đèn", ["Bác Tám"]),
            ("mấy giờ rồi", ["Quán Gió"]), ("không có gì", [])]
    labels = ["gửi Dì Út 2 triệu", "bật quạt số 3"]
    chance, stats = train_asr.hit_chance(real, labels)
    assert stats["real turns that say one of their terms"] == 0.25      # 1 of the 4 turns with terms
    assert stats["synthetic labels with a proper phrase"] == 0.5
    assert chance == 0.5                                                # 0.5 x 0.5 = the real 0.25


def test_synthetic_clip_context_uses_the_template():
    import random
    d = train_asr.TurnData.__new__(train_asr.TurnData)
    d.term_lists, d.extra_hit, d.n_terms = [["Cô Sáu", "Quán Gió"]], 1.0, 10
    text = d.extra_context("nhắn cho Dì Út nhé", random.Random(1))
    assert text.startswith("Vocabulary: ") and text.endswith(".") and "Dì Út" in text and "Cô Sáu" in text
