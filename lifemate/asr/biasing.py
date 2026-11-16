"""Context (bias) text for the recogniser, built only from what the runtime may see: the user profile and the
history (results of earlier tool calls). PhoWhisper takes it as prompt_ids (notebook 01: 10 terms)."""
from __future__ import annotations

import re

NAME_KEYS = {"name", "title", "display_name", "full_name", "nickname", "contact_name", "artist", "album", "place",
             "location", "room", "merchant", "label", "station", "store", "restaurant", "dish", "program"}
_EDGE = ".,!?;:\"'()[]{}…"


def _collect(obj, out: list[str]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in NAME_KEYS and isinstance(value, str) and 2 <= len(value) <= 40:
                out.append(value.strip())
            elif isinstance(value, (dict, list)):
                _collect(value, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect(item, out)


def proper_phrases(text: str) -> list[str]:
    """Runs of capitalised words, without the word that opens a sentence (capitalised because of its position):
    "Đã gửi cho Sếp Dũng." gives ["Sếp Dũng"] (eval/asr_benchmark.py: the names a reference says)."""
    words = (text or "").split()
    phrases, run, run_starts_sentence = [], [], False
    for i, raw in enumerate(words):
        word = raw.strip(_EDGE)
        sentence_start = i == 0 or words[i - 1][-1:] in ".!?:"
        if word and word[0].isupper() and not re.search(r"\d", word):
            if not run:
                run_starts_sentence = sentence_start
            run.append(word)
        else:
            run = _flush(run, run_starts_sentence, phrases)
        if raw[-1:] in ".!?:,;" and run:  # punctuation ends a phrase
            run = _flush(run, run_starts_sentence, phrases)
    _flush(run, run_starts_sentence, phrases)
    return [p for p in phrases if 2 <= len(p) <= 40]


def _flush(run: list[str], starts_sentence: bool, phrases: list[str]) -> list[str]:
    if starts_sentence:  # its first word is capitalised because it opens the sentence
        run = run[1:]
    if run:
        phrases.append(" ".join(run))
    return []


def bias_terms(sample: dict, max_terms: int = 10) -> list[str]:
    """Most recent first, deduplicated (case-insensitive)."""
    found: list[str] = []
    for turn in sample.get("history") or []:
        if turn.get("role") != "assistant":
            continue
        results = turn.get("tool_results") or []
        turn_terms: list[str] = []
        for i, _call in enumerate(turn.get("tool_calls") or []):  # each call's results before the earlier ones
            batch: list[str] = []
            _collect(results[i] if i < len(results) else None, batch)
            turn_terms = batch + turn_terms
        found = turn_terms + found
    profile = (sample.get("context") or {}).get("user_profile") or {}
    if isinstance(profile.get("name"), str):
        found.append(profile["name"])
    seen, terms = set(), []
    for term in found:
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(term)
        if len(terms) >= max_terms:
            break
    return terms


TEMPLATE = "Vocabulary: {terms}."


def bias_text(sample: dict, max_terms: int = 10, template: str = TEMPLATE) -> str | None:
    if max_terms <= 0:
        return None
    terms = bias_terms(sample, max_terms)
    return template.format(terms=", ".join(terms)) if terms else None

