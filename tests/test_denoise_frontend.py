"""Round 18: the optional denoiser step of the ASR front-end (no real denoiser: a stand-in function)."""
import numpy as np

from lifemate.asr import audio as A


def _noisy(level: float, n: int = 16000) -> np.ndarray:
    rng = np.random.default_rng(0)
    speech = np.sin(np.linspace(0, 800, n)).astype(np.float32) * 0.5
    speech[: n // 4] = 0.0
    return (speech + level * rng.standard_normal(n)).astype(np.float32)


def test_denoise_keeps_the_level_and_mixes_back(monkeypatch):
    monkeypatch.setitem(A._DENOISERS, "quiet", lambda x: x * 0.1)   # a separator returns any scale
    x = _noisy(0.01)
    out = A.preprocess(x, denoise="quiet")
    assert out.shape == x.shape and np.allclose(out, x, atol=1e-4)  # brought back to the input level
    monkeypatch.setitem(A._DENOISERS, "zero_tail", lambda x: np.where(np.arange(len(x)) < len(x) // 2, x, 0))
    half = A.preprocess(x, denoise="zero_tail", denoise_dry=0.5)
    assert np.abs(half[-100:]).max() > 0                            # the original is mixed back


def test_denoise_only_above_the_floor(monkeypatch):
    calls = []
    monkeypatch.setitem(A._DENOISERS, "count", lambda x: calls.append(1) or x)
    clean, noisy = _noisy(1e-5), _noisy(0.05)
    assert A.noise_floor_db(clean) < -60 < A.noise_floor_db(noisy)
    A.preprocess(clean, denoise="count", denoise_above_db=-60)
    assert calls == []
    A.preprocess(noisy, denoise="count", denoise_above_db=-60)
    assert calls == [1]
