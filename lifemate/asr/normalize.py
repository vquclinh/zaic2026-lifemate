"""Text normalisation and error rates for the ASR benchmark (word and character error rate on normalised text)."""
from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def _edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def error_counts(reference: str, hypothesis: str) -> dict:
    ref, hyp = normalize(reference), normalize(hypothesis)
    return {"word_errors": _edit_distance(ref.split(), hyp.split()), "words": len(ref.split()),
            "char_errors": _edit_distance(list(ref.replace(" ", "")), list(hyp.replace(" ", ""))),
            "chars": len(ref.replace(" ", ""))}


def corpus_rates(pairs: list[tuple[str, str]]) -> dict:
    totals = {"word_errors": 0, "words": 0, "char_errors": 0, "chars": 0}
    for ref, hyp in pairs:
        for k, v in error_counts(ref, hyp).items():
            totals[k] += v
    return {"wer": totals["word_errors"] / max(1, totals["words"]),
            "cer": totals["char_errors"] / max(1, totals["chars"]), **totals}


def oracle_rates(pairs: list[tuple[str, list[str]]]) -> dict:
    """Error rate of the best hypothesis in each N-best list (how much an N-best prompt can recover at most)."""
    best = []
    for ref, hyps in pairs:
        hyps = hyps or [""]
        best.append((ref, min(hyps, key=lambda h: error_counts(ref, h)["word_errors"])))
    return corpus_rates(best)
