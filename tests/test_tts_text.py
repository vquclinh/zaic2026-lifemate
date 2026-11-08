"""lifemate/synth/tts_text.py and tts_requests.py (ASR round 15): text for synthetic speech. Sentences are invented."""
import random
import re

from lifemate.synth.tts_requests import dense_request
from lifemate.synth.tts_text import (
    central,
    groups,
    read_code,
    read_int,
    region_of,
    speakable,
)


def test_read_int_north():
    rng = random.Random(0)
    assert read_int(0, "north", rng) == "không"
    assert read_int(10, "north", rng) == "mười"
    assert read_int(15, "north", rng) == "mười lăm"
    assert read_int(20, "north", rng) == "hai mươi"
    assert read_int(2_500_000, "north", rng) == "hai triệu năm trăm nghìn"
    assert read_int(1005, "north", random.Random(5)) in ("một nghìn không trăm lẻ năm", "một nghìn không trăm linh năm")


def test_read_int_regional_variants():
    south = {read_int(21, "south", random.Random(i)) for i in range(60)}
    assert {"hai mươi mốt", "hăm mốt", "hai mốt"} <= south
    assert all("ngàn" in read_int(15_000, "south", random.Random(i)) for i in range(5))


def test_speakable_has_no_digits_and_reads_each_form():
    rng = random.Random(1)
    for label in ["Chuyển 2.500.000 cho chị Lan lúc 21:30 nhé", "Mua 2 ly trà sữa 45k nha", "Pin còn 50% không",
                  "Gọi số 0903184622 giùm tui", "Đặt vé VN123 ngày 15/11", "Biển số 51A-123.45", "Lớp 9A3 họp lúc 7h",
                  "Nhiệt độ 36,5 độ", "Giảm còn 2,5 triệu"]:
        said = speakable(label, "north", rng)
        assert not re.search(r"\d", said), said
    assert "không chín không ba" in speakable("Gọi số 0903184622", "north", rng)
    assert "bốn mươi lăm ca" in speakable("trà sữa 45k", "north", random.Random(3)) or \
        "bốn lăm ca" in speakable("trà sữa 45k", "north", random.Random(3))
    assert speakable("Đặt vé VN123", "north", rng) == "Đặt vé vê en một hai ba"
    assert speakable("mười lăm tháng 11", "north", rng) == "mười lăm tháng mười một"
    assert "phần trăm" in speakable("giảm 50%", "north", rng)
    assert speakable("đặt Grab tới Highlands Coffee", "north", rng) == "đặt gráp tới hai lừn cà phê"


def test_central_words():
    rng = random.Random(0)
    assert central("Bây giờ mình làm gì vậy", rng, 1.0) == "Bây chừ tui làm chi rứa"
    assert central("Cái áo này để ở đâu", rng, 1.0) == "Cái áo ni để ở mô"
    assert central("Này, mở đèn", rng, 1.0) == "Này, mở đèn"


def test_region_of():
    assert region_of("Rứa thì đặt giùm tui nghe") == "central"
    assert region_of("Đặt dùm tui nha") == "south"
    assert region_of("Đặt hộ tôi nhé") == "north"
    assert region_of("Đặt xe") is None


def test_groups():
    assert groups("Mua 2 vé CGV lúc 7 giờ tối cho chị Lan") == ["number", "time", "name", "latin"]
    assert "dialect" in groups("Rứa thì để mô")


def test_dense_requests():
    rng = random.Random(7)
    rows = [dense_request(rng) for _ in range(300)]
    regions = {r for _, r in rows}
    assert regions == {"north", "central", "south"}
    for label, region in rows:
        assert label and label[0].isupper()
        said = speakable(label, region, rng)
        assert not re.search(r"\d", said), (label, said)
    assert sum("number" in groups(label) for label, _ in rows) > 250


def test_read_code():
    assert read_code("SE22") == "ét e hai hai"
