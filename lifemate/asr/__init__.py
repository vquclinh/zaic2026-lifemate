"""Speech recognition backends (Qwen3-ASR, PhoWhisper, gipformer), bias text and error rates.

Backends are imported lazily by `build_asr` so that torch is only needed when a real recogniser is used."""

from .base import ASRBackend, GoldASR, Transcripts, transcribe_sample


def build_asr(kind: str, **kwargs):
    if kind == "qwen3_asr":
        from .qwen3_asr import Qwen3ASR, Qwen3ASRConfig
        return Qwen3ASR(Qwen3ASRConfig(**kwargs))
    if kind == "phowhisper":
        from .phowhisper import PhoWhisper, PhoWhisperConfig
        return PhoWhisper(PhoWhisperConfig(**kwargs))
    if kind == "gipformer":
        from .gipformer import Gipformer, GipformerConfig
        return Gipformer(GipformerConfig(**kwargs))
    raise ValueError(f"unknown ASR backend {kind!r}")


__all__ = ["ASRBackend", "GoldASR", "Transcripts", "transcribe_sample", "build_asr"]
