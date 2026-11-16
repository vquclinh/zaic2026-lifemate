"""Speech recognition (PhoWhisper), bias text and error rates.

The backend is imported lazily by `build_asr` so that torch is only needed when a real recogniser is used."""

from .base import ASRBackend, GoldASR, Transcripts, transcribe_sample


def build_asr(kind: str, **kwargs):
    if kind == "phowhisper":
        from .phowhisper import PhoWhisper, PhoWhisperConfig
        return PhoWhisper(PhoWhisperConfig(**kwargs))
    raise ValueError(f"unknown ASR backend {kind!r}")


__all__ = ["ASRBackend", "GoldASR", "Transcripts", "transcribe_sample", "build_asr"]
