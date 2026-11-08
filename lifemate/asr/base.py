"""Recogniser interface and the transcripts of one sample."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from ..io.dataset import Split, user_turns


@dataclass
class Transcripts:
    final_nbest: list[str]  # hypotheses for the final request, most likely first
    history: dict[int, str] = field(default_factory=dict)  # history turn index -> 1-best text
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {"final_nbest": self.final_nbest, "history": {str(k): v for k, v in self.history.items()},
                "seconds": round(self.seconds, 3)}


class ASRBackend(Protocol):
    def transcribe(self, paths: list[str], nbest: int = 1, contexts: list[str | None] | None = None) \
            -> list[list[str]]:
        """One list of hypotheses per audio file, most likely first (deduplicated, at most `nbest`)."""
        ...


def transcribe_sample(asr: ASRBackend, split: Split, sample: dict, nbest: int, context: str | None = None,
                      history_context: bool = False) -> Transcripts:
    """History turns get the 1-best, the final request gets the N-best. `context` (bias text) is used for the
    final request, and for history turns too when `history_context` is set."""
    start = time.monotonic()
    turns = user_turns(sample)
    history = [t for t in turns if not t.is_final]
    final = turns[-1]
    out = Transcripts(final_nbest=[])
    if history:
        texts = asr.transcribe([str(split.audio_path(t.audio)) for t in history], nbest=1,
                               contexts=[context if history_context else None] * len(history))
        out.history = {t.index: (h[0] if h else "") for t, h in zip(history, texts)}
    out.final_nbest = asr.transcribe([str(split.audio_path(final.audio))], nbest=nbest, contexts=[context])[0] or [""]
    out.seconds = time.monotonic() - start
    return out


class GoldASR:
    """Returns the reference transcript (train only): isolates the language model from recognition errors."""

    def __init__(self, sample: dict):
        self.by_audio = {t.audio: t.reference or "" for t in user_turns(sample)}

    def transcribe(self, paths, nbest=1, contexts=None):
        out = []
        for p in paths:
            key = next((a for a in self.by_audio if str(p).endswith(a)), None)
            out.append([self.by_audio.get(key, "")])
        return out


def dedupe(texts: list[str], limit: int) -> list[str]:
    seen, out = set(), []
    for t in texts:
        t = " ".join((t or "").split())
        key = t.lower()
        if t and key not in seen:
            seen.add(key)
            out.append(t)
        if len(out) >= limit:
            break
    return out
