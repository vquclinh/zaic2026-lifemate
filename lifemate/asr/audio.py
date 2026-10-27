"""Audio loading. The organiser audio is 16 kHz mono 16-bit PCM WAV (checked on 3000 train/public files, 1.1-20.2 s),
which is what both recognisers expect, so resampling is only a safety net."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

TARGET_SR = 16000


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Mono float32 waveform in [-1, 1] at `target_sr`."""
    try:
        with wave.open(str(path), "rb") as w:
            sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            raise wave.Error("not 16-bit PCM")
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
    except wave.Error:
        import soundfile as sf  # other encodings
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
    if sr != target_sr:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    return audio


def duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()
