"""lifemate/synth/tts_style.py: TTS labels brought to the writing of the train references (invented sentences)."""
import random

from lifemate.synth.tts_style import Profile, plan, restyle

KEEP_NONE = {"pooled": 0.0, "keep_digits": {}, "keep_open": 0.0, "keep_close": {"nha": 0.0}, "keep_tui": 0.0,
             "add_question_mark": 1.0}
KEEP_ALL = {"pooled": 1.0, "keep_digits": {}, "keep_open": 1.0, "keep_close": {}, "keep_tui": 1.0,
            "add_question_mark": 0.0}


def test_numbers_in_words_and_openings_and_particles_removed():
    out = restyle("Ờ, đặt báo thức 9:30 sáng mai nha!", "north", random.Random(1), KEEP_NONE)
    assert out in ("Đặt báo thức chín giờ ba mươi sáng mai.", "Đặt báo thức chín giờ rưỡi sáng mai.")


def test_digit_forms_the_references_use():
    out = restyle("Chuyển 60k, giảm 15%, hạn 15/11, gọi 0912345678 lúc 9h", "north", random.Random(0), KEEP_ALL)
    assert out == "Chuyển 60 nghìn, giảm 15 phần trăm, hạn ngày 15 tháng 11, gọi 0912345678 lúc 9 giờ"


def test_grouped_amounts_and_phone_numbers_in_words():
    out = restyle("Trả 4.500.000 đồng cho số 0912345678", "north", random.Random(0), KEEP_NONE)
    assert out == "Trả bốn triệu năm trăm nghìn đồng cho số không chín một hai ba bốn năm sáu bảy tám"


def test_codes_are_left_alone():
    assert restyle("Mở VTV3 rồi tìm chuyến SE12 cho phòng A27-18", "north", random.Random(0), KEEP_NONE) == \
        "Mở VTV3 rồi tìm chuyến SE12 cho phòng A27-18"


def test_pronoun_and_question_mark():
    assert restyle("tui muốn biết mai mấy giờ có mưa", "south", random.Random(0), KEEP_NONE) == \
        "tôi muốn biết mai mấy giờ có mưa?"


def test_plan_matches_the_reference_rates():
    real = Profile.of(["Đặt báo thức chín giờ sáng.", "Hẹn tám giờ tối nhé.", "Nhắc lúc 7 giờ.", "Ừ, mai mười giờ nha."] * 5)
    tts = Profile.of(["Ờ, đặt báo thức 9 giờ sáng nha!", "Em ơi, hẹn 8 giờ tối nha."] * 10)
    p = plan(real, tts)
    assert abs(p["keep_digits"]["giờ"] - 0.25) < 1e-9
    assert abs(p["keep_open"] - 0.25) < 1e-9
    assert abs(p["keep_close"]["nha"] - 0.25) < 1e-9
