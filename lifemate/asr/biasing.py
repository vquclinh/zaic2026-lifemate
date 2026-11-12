"""Context (bias) text for the recogniser, built only from what the runtime may see: the user profile and the
history (results of earlier tool calls and the assistant's replies). The size of the list (0 / 10 / 30 terms) is an
ablation of the proposal (Section 6); Qwen3-ASR takes it as its system prompt, PhoWhisper as prompt_ids.

`extended` (notebook 04, G2) adds two sources the default list leaves out: proper-noun phrases of the assistant's
replies in the history (names it read back, such as "Sếp Dũng") and the place fields of the user profile. The text is
then capped at EXTENDED_MAX_CHARS characters, so the Whisper prompt stays below its token limit."""
from __future__ import annotations

import re

NAME_KEYS = {"name", "title", "display_name", "full_name", "nickname", "contact_name", "artist", "album", "place",
             "location", "room", "merchant", "label", "station", "store", "restaurant", "dish", "program"}
PROFILE_PLACES = ("city", "home_address", "work_address")
EXTENDED_MAX_CHARS = 240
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
    """Runs of capitalised words in a reply, without the word that opens a sentence (capitalised because of its
    position): "Đã gửi cho Sếp Dũng." gives ["Sếp Dũng"]."""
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


def bias_terms(sample: dict, max_terms: int = 10, extended: bool = False) -> list[str]:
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
        if extended:  # names in the reply, after the tool results they usually repeat
            turn_terms = turn_terms + proper_phrases(turn.get("text") or "")
        found = turn_terms + found
    profile = (sample.get("context") or {}).get("user_profile") or {}
    if isinstance(profile.get("name"), str):
        found.append(profile["name"])
    if extended:  # the city, then each part of the addresses ("88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng")
        for key in PROFILE_PLACES:
            if isinstance(profile.get(key), str):
                found += [part.strip() for part in profile[key].split(",") if 2 <= len(part.strip()) <= 40]
    seen, terms = set(), []
    for term in found:
        key = term.lower()
        if key in seen or (extended and any(key in t.lower() for t in terms)):  # extended: no fragment of a kept term
            continue
        seen.add(key)
        terms.append(term)
        if len(terms) >= max_terms:
            break
    return terms


TEMPLATE = "Vocabulary: {terms}."


def said(terms: list[str], text: str) -> bool:
    """Whether the text says one of the terms (case-insensitive)."""
    low = (text or "").lower()
    return any(t.lower() in low for t in terms)


def borrowed_terms(label: str, lists: list[list[str]], rng, hit_prob: float, max_terms: int = 10) -> list[str]:
    """Bias terms for a synthetic clip, shaped like a real request's (round 27, S1 redo): the term list of a random
    real request (names the clip does not say, as most real lists are for their turn), and with probability
    `hit_prob` one proper phrase of the label put at a random place of it (a full list keeps its length). Without
    this a synthetic clip never has a prompt, and the recogniser, which is always prompted when it serves, is trained
    with a prompt on a far smaller share of its turns."""
    terms = list(rng.choice(lists)) if lists else []
    phrases = proper_phrases(label)
    if phrases and rng.random() < hit_prob:
        hit = rng.choice(phrases)
        terms = [t for t in terms if t.lower() != hit.lower()][: max_terms - 1]
        terms.insert(rng.randint(0, len(terms)), hit)
    return terms[:max_terms]


def bias_text(sample: dict, max_terms: int = 10, template: str = TEMPLATE,
              extended: bool = False) -> str | None:
    if max_terms <= 0:
        return None
    terms = bias_terms(sample, max_terms, extended)
    if extended:  # keep whole terms, most recent first, within the character budget
        kept, size = [], 0
        for term in terms:
            if size + len(term) + 2 > EXTENDED_MAX_CHARS:
                break
            kept.append(term)
            size += len(term) + 2
        terms = kept
    return template.format(terms=", ".join(terms)) if terms else None

