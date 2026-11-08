"""eval/asr_groups.py (ASR step 0): word alignment and error groups. Sentences are invented."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from asr_groups import (
    align,
    group_of,
    is_latin,
    strip_tones,
    tokens_cased,
    word_errors,
)

from lifemate.asr.normalize import error_counts, normalize


def groups(ref_text: str, hyp_text: str) -> list[str]:
    ref, hyp, cased = normalize(ref_text).split(), normalize(hyp_text).split(), tokens_cased(ref_text)
    return [group_of(ref, cased, hyp, sp) for sp in align(ref, hyp)]


def test_alignment_matches_edit_distance():
    for ref, hyp in [("a b c d", "a x c d"), ("a b c", "a b c d e"), ("a b c d", "d"), ("", "a b"), ("a b", "")]:
        r, h = ref.split(), hyp.split()
        assert word_errors(r, h) == error_counts(ref, hyp)["word_errors"]


def test_adjacent_errors_form_one_span():
    ref, hyp = normalize("đặt lịch lúc hai mươi hai giờ").split(), normalize("đặt lịch lúc hai mươi giờ").split()
    assert align(ref, hyp) == [(5, 6, 5, 5)]


def test_groups():
    assert groups("Hẹn khám lúc hai mươi hai giờ", "Hẹn khám lúc hai mươi giờ") == ["number"]
    assert groups("Nhắc tôi chiều mai đi chợ", "Nhắc tôi sáng mai đi chợ") == ["time"]
    assert groups("Gọi cho chị Thục Đoan nhé", "Gọi cho chị thục đoàn nhé") == ["name"]
    assert groups("Mở ứng dụng Fresh Mart giúp tôi", "Mở ứng dụng phát mát giúp tôi") == ["latin"]
    assert groups("Tắt đèn phòng khách", "Tắt đen phòng khách") == ["tone"]
    assert groups("Tắt đèn phòng khách", "Tắt quạt phòng khách") == ["other"]


def test_helpers():
    assert strip_tones("Đường Lê Lợi") == "Duong Le Loi"
    assert strip_tones("đèn") == "den"
    assert is_latin("Fresh") and is_latin("Mart") and not is_latin("Hoa") and not is_latin("Lan")
    assert not is_latin("Nguyen") and not is_latin("Truong") and is_latin("Coffee") and is_latin("Smart")
    assert tokens_cased("Chào, anh Bình!") == ["Chào", "anh", "Bình"]
