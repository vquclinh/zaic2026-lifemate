"""Round 18: the optional denoiser step of the ASR front-end (no real denoiser: a stand-in model)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lifemate.asr import audio as A  # noqa: E402


class Halve(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x * 0.5


def _noisy(level: float, n: int = 16000) -> np.ndarray:
    rng = np.random.default_rng(0)
    speech = np.sin(np.linspace(0, 800, n)).astype(np.float32) * 0.5
    speech[: n // 4] = 0.0
    return (speech + level * rng.standard_normal(n)).astype(np.float32)


def test_denoise_runs_and_mixes_back(monkeypatch):
    monkeypatch.setitem(A._DENOISERS, "halve", Halve())
    x = _noisy(0.01)
    out = A.preprocess(x, denoise="halve")
    assert out.shape == x.shape and np.allclose(out, x * 0.5, atol=1e-6)
    out = A.preprocess(x, denoise="halve", denoise_dry=0.5)
    assert np.allclose(out, x * 0.75, atol=1e-6)


def test_denoise_only_above_the_floor(monkeypatch):
    monkeypatch.setitem(A._DENOISERS, "halve", Halve())
    clean, noisy = _noisy(1e-5), _noisy(0.05)
    assert A.noise_floor_db(clean) < -60 < A.noise_floor_db(noisy)
    assert np.allclose(A.preprocess(clean, denoise="halve", denoise_above_db=-60), clean)
    assert np.allclose(A.preprocess(noisy, denoise="halve", denoise_above_db=-60), noisy * 0.5, atol=1e-6)
