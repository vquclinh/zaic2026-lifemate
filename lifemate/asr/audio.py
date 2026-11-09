"""Audio loading. The organiser audio is 16 kHz mono 16-bit PCM WAV (checked on 3000 train/public files, 1.1-20.2 s),
which is what both recognisers expect, so resampling is only a safety net."""
from __future__ import annotations

import logging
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


def cudnn_check(torch) -> bool:
    """Probes the Whisper front-end convolution (forward and backward, float32, bfloat16 and float16, real shapes); if
    cuDNN fails with the Colab library mismatch, turns cuDNN off for this process. Used before training."""
    if not torch.cuda.is_available() or not torch.backends.cudnn.enabled:
        return False
    try:
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x = torch.randn(2, 80, 3000, device="cuda", dtype=dtype, requires_grad=True)
            w = torch.randn(1280, 80, 3, device="cuda", dtype=dtype, requires_grad=True)
            torch.nn.functional.conv1d(x, w, padding=1).float().sum().backward()
        torch.cuda.synchronize()
        return True
    except RuntimeError as err:
        if "CUDNN" not in str(err).upper():
            raise
        logging.getLogger("lifemate").warning("cuDNN failed (%s); running without cuDNN",
                                              str(err).splitlines()[0][:160])
        torch.backends.cudnn.enabled = False
        return False


def cudnn_safe(torch, fn):
    """Runs fn(); if cuDNN fails to load its kernels (Colab mixes the system cuDNN with the one torch ships:
    CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH), turns cuDNN off for this process and runs fn() again. Only the
    convolution front-end of the speech encoders uses cuDNN, so the slowdown is small."""
    try:
        return fn()
    except RuntimeError as err:
        if "CUDNN" not in str(err).upper() or not torch.backends.cudnn.enabled:
            raise
        logging.getLogger("lifemate").warning("cuDNN failed (%s); retrying without cuDNN",
                                              str(err).splitlines()[0][:160])
        torch.backends.cudnn.enabled = False
        return fn()


# -- front-end (notebook 01 variants) ------------------------------------------------------------------
FRAME = 320  # 20 ms at 16 kHz


def frame_db(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // FRAME
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[: n * FRAME].reshape(n, FRAME)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1) + 1e-12))


def voiced_frames(audio: np.ndarray, split: float = 0.35) -> np.ndarray:
    """Energy voice activity per 20 ms frame: above the noise floor (10th percentile) by `split` of the distance
    to the speech level (90th percentile). The organiser audio mixes clean files (floor near -88 dB) and noisy ones
    (floor -40 dB and above), so the threshold is relative to each file."""
    db = frame_db(audio)
    if len(db) == 0:
        return np.zeros(0, dtype=bool)
    floor, speech = np.percentile(db, 10), np.percentile(db, 90)
    return db > floor + split * (speech - floor)


def noise_floor_db(audio: np.ndarray) -> float:
    """The file's noise floor: the 10th percentile of its 20 ms frame levels (clean files near -88 dB, noisy ones
    -40 dB and above)."""
    db = frame_db(audio)
    return float(np.percentile(db, 10)) if len(db) else -120.0


_DENOISERS: dict = {}


def _denoise(audio: np.ndarray, name: str = "dns64", dry: float = 0.0) -> np.ndarray:
    """Speech enhancement before recognition (round 18 measurement): the Demucs waveform denoiser (Defossez et al.,
    Interspeech 2020; facebookresearch/denoiser, `pip install --no-deps denoiser==0.1.5`, weights CC BY-NC 4.0),
    16 kHz in and out. `dry` mixes back that share of the original (enhancement artifacts can hurt recognition)."""
    import torch
    model = _DENOISERS.get(name)
    if model is None:
        from denoiser import pretrained
        model = getattr(pretrained, name)().eval().to("cuda" if torch.cuda.is_available() else "cpu")
        _DENOISERS[name] = model
    device = next(model.parameters()).device
    with torch.inference_mode():
        out = model(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(device)[None, None])
    out = out[0, 0, :len(audio)].float().cpu().numpy()
    if len(out) < len(audio):
        out = np.pad(out, (0, len(audio) - len(out)))
    return ((1.0 - dry) * out + dry * audio).astype(np.float32)


def preprocess(audio: np.ndarray, trim: bool = False, max_pause: float | None = None, keep_pause: float = 0.15,
               target_dbfs: float | None = None, margin: float = 0.1, denoise: str | None = None,
               denoise_dry: float = 0.0, denoise_above_db: float | None = None) -> np.ndarray:
    """Optional front-end before recognition, each step a variant measured on dev:
    - trim: cut leading and trailing non-speech, keeping `margin` seconds;
    - max_pause: shorten every pause inside the utterance that is longer than this to `keep_pause` seconds (the
      organiser audio has artificial mid-sentence pauses: 28% of train files pause 0.4 s or more);
    - target_dbfs: scale the speech level (90th percentile frame) to this level, peak-limited to 0.99;
    - denoise: run that denoiser first (see denoise()), only on files whose noise floor is above `denoise_above_db`
      when it is set."""
    if denoise and (denoise_above_db is None or noise_floor_db(audio) > denoise_above_db):
        audio = _denoise(audio, denoise, denoise_dry)
    voiced = voiced_frames(audio)
    idx = np.where(voiced)[0]
    if len(idx) == 0:
        return audio
    out = audio
    if trim:
        pad = int(margin / 0.02)
        start, end = max(0, idx[0] - pad) * FRAME, min(len(voiced), idx[-1] + 1 + pad) * FRAME
        out, voiced = out[start:end], voiced[max(0, idx[0] - pad): min(len(voiced), idx[-1] + 1 + pad)]
        idx = np.where(voiced)[0]
    if max_pause is not None and len(idx) > 1:
        keep = int(round(keep_pause / 0.02))
        limit = int(round(max_pause / 0.02))
        pieces, cursor, run_start = [], 0, None
        for f in range(idx[0], idx[-1] + 1):
            if not voiced[f]:
                if run_start is None:
                    run_start = f
                continue
            if run_start is not None and f - run_start > limit:
                half = keep // 2
                pieces.append(out[cursor * FRAME:(run_start + half) * FRAME])
                cursor = f - (keep - half)
            run_start = None
        pieces.append(out[cursor * FRAME:])
        out = np.concatenate(pieces)
    if target_dbfs is not None:
        db = frame_db(out)
        if len(db):
            gain = 10 ** ((target_dbfs - np.percentile(db, 90)) / 20)
            peak = float(np.abs(out).max()) or 1.0
            out = out * min(gain, 0.99 / peak)
    return out.astype(np.float32)


def load_for_asr(path: str | Path, options: dict | None = None) -> np.ndarray:
    audio = load_audio(path)
    return preprocess(audio, **options) if options else audio
