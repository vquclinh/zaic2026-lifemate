"""lifemate/asr/match.py: a synthetic clip takes a real recording's band edge, level, silences and noise floor."""
import random

import numpy as np

from lifemate.asr.audio import frame_db, voiced_frames
from lifemate.asr.match import cutoff_hz, match_real, usable

SR = 16000


def clip(seconds=1.5, lead=0.05, seed=0):
    """An invented 'TTS' clip: a loud harmonic tone with energy up to 7.5 kHz, almost no silence, no noise."""
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * f * t) / (1 + k) for k, f in enumerate((180, 900, 2500, 5200, 7400)))
    gap = np.zeros(int(lead * SR))
    rng = np.random.default_rng(seed)
    return np.concatenate([gap, 0.5 * tone / np.abs(tone).max(), gap]) + rng.normal(0, 1e-5, int(seconds * SR) + 2 * len(gap))


def test_cutoff_follows_the_band():
    a = clip()
    from scipy.signal import butter, sosfilt
    low = sosfilt(butter(8, 4500, "low", fs=SR, output="sos"), a)
    assert cutoff_hz(a) > 7000 and cutoff_hz(low) < 5200


def test_a_clip_takes_the_donor_measurements():
    donor = {"level": -21.0, "floor": -55.0, "lead": 0.46, "tail": 0.3, "cutoff": 5000.0}
    bank = [np.random.default_rng(1).normal(0, 0.01, SR).astype(np.float32)]
    out = match_real(clip(), donor, bank, random.Random(3))
    db = frame_db(out)
    voiced = voiced_frames(out)
    idx = np.where(voiced)[0]
    assert abs(np.percentile(db, 90) - donor["level"]) < 1.5
    assert abs(np.percentile(db, 10) - donor["floor"]) < 3.0
    assert abs(idx[0] * 320 / SR - donor["lead"]) < 0.06
    assert cutoff_hz(out) < 5600


def test_an_unbanded_donor_keeps_the_band_and_bad_rows_are_skipped():
    donor = {"level": -30.0, "floor": -80.0, "lead": 0.1, "tail": 0.1, "cutoff": 7900.0}
    out = match_real(clip(), donor, [], random.Random(0))
    assert cutoff_hz(out) > 7000
    assert usable(donor) and not usable({**donor, "cutoff": float("nan")}) and not usable({"level": -20})


def test_rate_factor_reaches_the_donor_rate_within_bounds():
    from lifemate.asr.match import MAX_RATE, MIN_RATE, rate_factor, words_of
    assert words_of("bật đèn , phòng khách nhé !") == 5
    assert abs(rate_factor(4, 2.0, 3.0) - 1.5) < 1e-9          # 2 words/s played 1.5x faster speaks at 3 words/s
    assert rate_factor(4, 2.0, 9.0) == MAX_RATE and rate_factor(4, 2.0, 0.5) == MIN_RATE
    assert rate_factor(0, 2.0, 3.0) == 1.0 and rate_factor(4, 2.0, None) == 1.0 and rate_factor(4, 2.0, float("nan")) == 1.0


def test_a_clip_is_sped_up_to_the_donor_rate():
    donor = {"level": -21.0, "floor": -60.0, "lead": 0.0, "tail": 0.0, "cutoff": 8000.0}
    bank = [np.random.default_rng(1).normal(0, 0.001, SR).astype(np.float32)]
    a = clip(seconds=2.0, lead=0.0)
    same = match_real(a, donor, bank, random.Random(3))
    fast = match_real(a, {**donor, "rate": 3.0}, bank, random.Random(3), words=4)   # ~2 words/s -> 3 words/s
    assert abs(len(fast) - 4 / 3.0 * SR) < 0.01 * SR and len(fast) < 0.75 * len(same)   # 4 words at 3 words/s
    assert len(match_real(a, {**donor, "rate": 3.0}, bank, random.Random(3))) == len(same)   # no word count: no change


def _centroid(audio):
    spec = np.abs(np.fft.rfft(audio)) ** 2
    return float((spec * np.fft.rfftfreq(len(audio), 1 / SR)).sum() / spec.sum())


def test_the_equaliser_moves_a_dark_clip_towards_a_bright_one():
    from scipy.signal import butter, sosfilt

    from lifemate.asr.match import EQ_MAX_DB, apply_eq, fit_eq, spectrum_db
    dark = [sosfilt(butter(1, 1500, "low", fs=SR, output="sos"), clip(seed=i)) for i in range(4)]
    bright = [sosfilt(butter(1, 300, "high", fs=SR, output="sos"), clip(seed=i)) for i in range(4)]
    eq = fit_eq([spectrum_db(b) for b in bright], [spectrum_db(d) for d in dark])
    assert eq["ref"] == 4 and max(abs(g) for g in eq["db"]) <= EQ_MAX_DB
    assert np.interp(2500, eq["freqs"], eq["db"]) > np.interp(180, eq["freqs"], eq["db"]) + 6   # treble up, bass down
    out = apply_eq(dark[0], eq)
    assert len(out) == len(dark[0])
    # the invented clip's top tones (5.2, 7.4 kHz) lie above EQ_TOP, where the gain is only held: a third of the way
    assert _centroid(out) - _centroid(dark[0]) > 0.35 * (_centroid(bright[0]) - _centroid(dark[0]))
    donor = {"level": -21.0, "floor": -60.0, "lead": 0.1, "tail": 0.1, "cutoff": 8000.0}
    assert _centroid(match_real(dark[0], donor, [], random.Random(0), eq=eq)) > _centroid(match_real(dark[0], donor, [], random.Random(0)))


def test_each_donor_has_its_own_curve():
    from scipy.signal import butter, sosfilt

    from lifemate.asr.match import donor_eq, fit_eq, spectrum_db
    dark = [sosfilt(butter(1, 1500, "low", fs=SR, output="sos"), clip(seed=i)) for i in range(3)]
    reals = [sosfilt(butter(1, 300, "high", fs=SR, output="sos"), clip(seed=0)),
             sosfilt(butter(1, 1000, "low", fs=SR, output="sos"), clip(seed=1))]
    eq = fit_eq([spectrum_db(r) for r in reals], [spectrum_db(d) for d in dark], ["/a/bright.wav", "/a/dark.wav"])
    bright_eq, dark_eq = donor_eq(eq, {"path": "/a/bright.wav"}), donor_eq(eq, {"path": "/a/dark.wav"})
    at = lambda e, f: np.interp(f, e["freqs"], e["db"])
    assert at(bright_eq, 3000) - at(bright_eq, 300) > at(dark_eq, 3000) - at(dark_eq, 300) + 3
    assert donor_eq(eq, {"path": "/a/other.wav"}) is eq and donor_eq(eq, {}) is eq
    donor = {"level": -21.0, "floor": -60.0, "lead": 0.1, "tail": 0.1, "cutoff": 8000.0}
    out_b = match_real(dark[0], {**donor, "path": "/a/bright.wav"}, [], random.Random(0), eq=eq)
    out_d = match_real(dark[0], {**donor, "path": "/a/dark.wav"}, [], random.Random(0), eq=eq)
    assert _centroid(out_b) > _centroid(out_d)
