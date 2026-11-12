"""scripts/audio_eda.py on synthetic tones (no recording needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audio_eda import compare, features, ks


def _tone(freq: float, noise: float, seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(16000 * seconds)) / 16000
    voice = 0.3 * np.sign(np.sin(2 * np.pi * freq * t)) * (np.sin(2 * np.pi * 1.5 * t) > 0)   # bursts with pauses
    lead = np.zeros(8000)
    return (np.concatenate([lead, voice]) + noise * rng.standard_normal(len(t) + 8000)).astype(np.float32)


def test_features_follow_the_signal():
    clean, noisy = features(_tone(120, 0.0005)), features(_tone(120, 0.05))
    assert clean["snr"] > noisy["snr"] + 15 and abs(clean["f0"] - 120) < 8
    assert 0.4 <= clean["lead"] <= 0.6 and 0.25 <= clean["max_pause"] <= 0.4 and clean["clip"] == 0
    assert features(np.zeros(100, dtype=np.float32)) is None


def test_compare_flags_only_the_feature_that_differs():
    ref = [features(_tone(120, 0.002 * (1 + i % 5), seed=i)) for i in range(20)]
    same = [features(_tone(120, 0.002 * (1 + i % 5), seed=100 + i)) for i in range(20)]
    high = [features(_tone(230, 0.002 * (1 + i % 5), seed=200 + i)) for i in range(20)]
    assert ks(np.arange(10.0), np.arange(10.0)) == 0 and ks(np.arange(10.0), np.arange(20.0, 30.0)) == 1
    line = lambda text, key: next(x for x in text.splitlines() if x.startswith(f"| {key} |"))
    assert "DIFFERENT" not in line(compare(ref, same), "f0")
    assert "DIFFERENT" in line(compare(ref, high), "f0")


def test_texts_and_rate_from_a_split_and_a_manifest(tmp_path):
    import json

    from audio_eda import manifest_texts, real_path, split_texts, with_rate
    split = tmp_path / "train"
    split.mkdir()
    rows = [{"id": "a1", "audio": "audio/a1/t1.wav", "audio_text": "đặt báo thức sáu giờ",
             "history": [{"role": "user", "audio": "audio/a1/t0.wav", "audio_text": "chào em"},
                         {"role": "assistant", "content": "dạ"}]},
            {"id": "b2", "audio": "audio/b2/t0.wav", "audio_text": "tắt quạt"}]
    (split / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (split / "train_tools_catalog.json").write_text("{}")
    (tmp_path / "ids.txt").write_text("a1\n")
    texts = split_texts(str(split), str(tmp_path / "ids.txt"))
    assert [t["text"] for t in texts] == ["chào em", "đặt báo thức sáu giờ"]
    assert texts[1]["path"] == real_path(split / "audio/a1/t1.wav")
    (tmp_path / "tts").mkdir()
    (tmp_path / "tts" / "manifest.jsonl").write_text(json.dumps({"audio": "c0.wav", "label": "mở nhạc"}) + "\n")
    assert manifest_texts([str(tmp_path / "tts" / "manifest.jsonl")]) == [
        {"path": real_path(tmp_path / "tts" / "c0.wav"), "text": "mở nhạc"}]
    row = with_rate({"path": str(split / "audio/a1/t1.wav"), "span": 2.5}, {t["path"]: t["text"] for t in texts})
    assert row["words"] == 5 and abs(row["rate"] - 2.0) < 1e-9
    assert "rate" not in with_rate({"path": str(tmp_path / "other.wav"), "span": 2.0}, {})


def test_eq_table_reads_the_curve():
    from audio_eda import eq_table
    eq = {"freqs": [0.0, 4000.0, 8000.0], "db": [-10.0, 10.0, 10.0], "ref": 3, "new": 2}
    table = eq_table(eq)
    assert "| 2000 Hz | +0.0 dB |" in table and "| 6000 Hz | +10.0 dB |" in table and "(2)" in table


def test_eq_table_shows_the_spread_of_the_own_curves():
    from audio_eda import eq_table
    eq = {"freqs": [0.0, 8000.0], "db": [0.0, 0.0], "ref": 2, "new": 2, "donors": {"a": [-4.0, -4.0], "b": [6.0, 6.0]}}
    table = eq_table(eq)
    assert "2 curves of their own" in table and "| 1000 Hz | +0.0 dB | -3.0 / +1.0 / +5.0 |" in table
