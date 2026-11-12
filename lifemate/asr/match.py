"""Synthetic speech made to look like the organisers' recordings before a recogniser is trained on it (round 27, S1).

Round 24's audio EDA found the TTS clips of round 15 far from the real train audio on what training-time augmentation
does not touch: speech level (p50 -15.4 vs -21.2 dB), silence before the speech (0.08 vs 0.46 s), spectrum (centroid
425 vs 994 Hz; about 80% of the real files are band-limited somewhere between 4.5 and 7 kHz) and noise floor (SNR p10
34.6 vs 16.2 dB). `match_real` gives one clip the measurements of one real recording (a *donor*, a row of
scripts/audio_eda.py features): the clip is cut to its speech, low-passed at the donor's band edge, scaled to the
donor's speech level, padded with the donor's lead and tail silence, and the organisers' own noise (non-speech parts
of train files) is added at the donor's noise floor.

Speaking rate (the user, who listened to the recordings: the speakers talk fast and swallow their words on purpose):
when the clip's word count is known and the donor has a rate (words per second of speech, scripts/audio_eda.py
--texts), the clip is first resampled so its rate becomes the donor's (factor kept within MIN_RATE..MAX_RATE). The
resampling also raises the pitch of a sped-up clip (the TTS voices are lower than the speakers: f0 p50 166 vs 229 Hz).
Swallowed words cannot be made by signal processing; only real recordings carry them.

Spectral balance (cell 27's first run: after the steps above the clips still had their energy much lower in frequency
than the recordings, centroid p50 418 vs 998 Hz, so their 99.9% band edge stayed lower too): `fit_eq` compares the
mean voiced spectrum of real recordings with that of the TTS clips (each file normalised to unit power, in dB, the
median over files per frequency)
and keeps the difference up to EQ_TOP, smoothed and within +-EQ_MAX_DB, as an equaliser; `match_real` applies it
before the donor's band edge. Above EQ_TOP the gain is held (many real files are band-limited there; the donor's
low-pass takes care of the edge). Cell 27's second run: with one curve for all clips the median centroid matched (996
vs 998 Hz) but the spread did not (p10-p90 675-1410 vs 328-1830 Hz: every phone and speaker sounds different), so
`fit_eq` also keeps one curve per real recording (its own spectrum against the TTS median, smoothed over
EQ_DONOR_SMOOTH bins so that only the colour of the channel and voice is kept), and a clip takes its donor's curve.
"""
from __future__ import annotations

import random

import numpy as np

from .audio import FRAME, frame_db, voiced_frames

SR = 16000
CUT_SHARE = 0.999   # the band edge: the frequency below which this share of the voiced energy lies
DONOR_KEYS = ("level", "floor", "lead", "tail", "cutoff")
MIN_RATE, MAX_RATE = 0.75, 1.6   # the most a clip is slowed down / sped up to reach the donor's speaking rate
EQ_TOP, EQ_MAX_DB, EQ_SMOOTH = 4000.0, 15.0, 5   # equaliser: fitted up to 4 kHz, gains within +-15 dB, 5-bin average
EQ_DONOR_SMOOTH = 9   # one recording's curve: 9 bins (450 Hz), so its formants are not copied, only its colour


def words_of(text: str | None) -> int:
    """Spoken words of a transcript: whitespace tokens with a letter or a digit."""
    return sum(any(ch.isalnum() for ch in tok) for tok in (text or "").split())


def rate_factor(words: int, seconds: float, donor_rate: float | None) -> float:
    """How much faster the clip must be played to speak at the donor's rate (1.0 when either is unknown)."""
    if not words or seconds <= 0 or not donor_rate or not np.isfinite(donor_rate) or donor_rate <= 0:
        return 1.0
    return float(min(MAX_RATE, max(MIN_RATE, donor_rate / (words / seconds))))


def cutoff_hz(audio: np.ndarray, voiced: np.ndarray | None = None) -> float:
    """The frequency below which CUT_SHARE of the energy of the voiced 20 ms frames lies (nan without voiced frames)."""
    n = len(audio) // FRAME
    if n == 0:
        return float("nan")
    voiced = voiced_frames(audio) if voiced is None else voiced
    frames = audio[: n * FRAME].reshape(n, FRAME)[voiced[:n]]
    if not len(frames):
        return float("nan")
    power = (np.abs(np.fft.rfft(frames * np.hanning(FRAME), axis=1)) ** 2).sum(0)
    cum = np.cumsum(power) / (power.sum() + 1e-20)
    return float(np.fft.rfftfreq(FRAME, 1 / SR)[min(int(np.searchsorted(cum, CUT_SHARE)), len(cum) - 1)])


def spectrum_db(audio: np.ndarray) -> np.ndarray | None:
    """Mean power spectrum of the voiced 20 ms frames, normalised to unit total power, in dB (FRAME // 2 + 1 bins of
    50 Hz); None without voiced frames."""
    n = len(audio) // FRAME
    if n == 0:
        return None
    frames = audio[: n * FRAME].reshape(n, FRAME)[voiced_frames(audio)[:n]]
    if not len(frames):
        return None
    power = (np.abs(np.fft.rfft(frames * np.hanning(FRAME), axis=1)) ** 2).mean(0)
    return 10 * np.log10(power / (power.sum() + 1e-20) + 1e-12)


def eq_curve(diff: np.ndarray, smooth: int = EQ_SMOOTH) -> np.ndarray:
    """A dB difference made an equaliser: smoothed, held above EQ_TOP, centred on its median below EQ_TOP, kept within
    +-EQ_MAX_DB."""
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    half = smooth // 2
    diff = np.convolve(np.pad(diff, half, mode="edge"), np.ones(smooth) / smooth, "valid")
    below = freqs <= EQ_TOP
    diff = np.where(below, diff, diff[below][-1])
    return np.clip(diff - np.median(diff[below]), -EQ_MAX_DB, EQ_MAX_DB)


def fit_eq(ref: list[np.ndarray], new: list[np.ndarray], ref_paths: list[str] | None = None) -> dict:
    """The equaliser that moves the median spectrum of `new` (spectrum_db of each file) to that of `ref` ("db"), and,
    with ref_paths (the file of each ref spectrum), one per real recording that moves it to that recording's spectrum
    ("donors": path -> dB per bin)."""
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    target = np.median(new, axis=0)
    eq = {"freqs": [float(f) for f in freqs], "db": [round(float(d), 2) for d in eq_curve(np.median(ref, axis=0) - target)],
          "ref": len(ref), "new": len(new)}   # median: band-limited files do not drag the top bins
    if ref_paths is not None:
        assert len(ref_paths) == len(ref)
        eq["donors"] = {p: [round(float(d), 1) for d in eq_curve(r - target, EQ_DONOR_SMOOTH)] for p, r in zip(ref_paths, ref)}
    return eq


def donor_eq(eq: dict, donor: dict) -> dict:
    """The donor recording's own curve when the equaliser has one, else the shared one."""
    own = (eq.get("donors") or {}).get(donor.get("path"))
    return {"freqs": eq["freqs"], "db": own} if own is not None else eq


def apply_eq(audio: np.ndarray, eq: dict) -> np.ndarray:
    """The clip through the equaliser (gains interpolated over the whole spectrum of the clip, zero-padded)."""
    n = len(audio) + 2 * FRAME
    spec = np.fft.rfft(audio, n)
    gain = 10 ** (np.interp(np.fft.rfftfreq(n, 1 / SR), eq["freqs"], eq["db"]) / 20)
    return np.fft.irfft(spec * gain, n)[: len(audio)]


def usable(row: dict) -> bool:
    return all(isinstance(row.get(k), (int, float)) and np.isfinite(row[k]) for k in DONOR_KEYS)


def _tile(segment: np.ndarray, length: int, rng: random.Random) -> np.ndarray:
    long = np.tile(segment, length // max(1, len(segment)) + 2)
    start = rng.randrange(0, len(long) - length)
    return long[start:start + length]


def match_real(audio: np.ndarray, donor: dict, bank: list[np.ndarray], rng: random.Random,
               words: int | None = None, eq: dict | None = None) -> np.ndarray:
    """One clip with the donor recording's speaking rate (when `words` is given), the real spectral balance (when `eq`
    is given), the donor's band edge, speech level, lead / tail silence and noise floor."""
    from scipy.signal import butter, resample_poly, sosfilt
    voiced = voiced_frames(audio)
    idx = np.where(voiced)[0]
    if not len(idx):
        return audio.astype(np.float32)
    a = audio[idx[0] * FRAME: (idx[-1] + 1) * FRAME].astype(np.float64)
    factor = rate_factor(words or 0, len(a) / SR, donor.get("rate"))
    if abs(factor - 1.0) > 0.01:   # played faster (factor > 1) or slower at the same sampling rate
        a = resample_poly(a, 100, round(100 * factor))
    if eq:
        a = apply_eq(a, donor_eq(eq, donor))
    if donor["cutoff"] < 0.95 * SR / 2:   # a band-limited donor: the clip gets the same edge
        a = sosfilt(butter(8, donor["cutoff"], "low", fs=SR, output="sos"), a)
    level = np.percentile(frame_db(a), 90) if len(a) >= FRAME else -100.0
    a *= 10 ** ((donor["level"] - level) / 20)
    lead, tail = int(max(0.0, donor["lead"]) * SR), int(max(0.0, donor["tail"]) * SR)
    a = np.concatenate([np.zeros(lead), a, np.zeros(tail)])
    if bank:
        noise = _tile(rng.choice(bank).astype(np.float64), len(a), rng)
        rms = float(np.sqrt((noise ** 2).mean() + 1e-20))
        a += noise * (10 ** (donor["floor"] / 20) / rms)
    peak = float(np.abs(a).max())
    return (a / peak * 0.99 if peak > 0.99 else a).astype(np.float32)
