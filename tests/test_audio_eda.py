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
