"""Context (bias) text for the recogniser, built only from what the runtime may see: the user profile and the
results of earlier tool calls in the history. The size of the list (0 / 10 / 30 terms) is an ablation of the
proposal (Section 6); Qwen3-ASR takes it as its system prompt, PhoWhisper as prompt_ids."""
from __future__ import annotations

from ..io.dataset import iter_assistant_calls

NAME_KEYS = {"name", "title", "display_name", "full_name", "nickname", "contact_name", "artist", "album", "place",
             "location", "room", "merchant", "label", "station", "store", "restaurant", "dish", "program"}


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


def bias_terms(sample: dict, max_terms: int = 10) -> list[str]:
    """Most recent first, deduplicated (case-insensitive)."""
    found: list[str] = []
    for call, result in iter_assistant_calls(sample):
        batch: list[str] = []
        _collect(result, batch)
        found = batch + found
    profile = (sample.get("context") or {}).get("user_profile") or {}
    if isinstance(profile.get("name"), str):
        found.append(profile["name"])
    seen, terms = set(), []
    for term in found:
        if term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
        if len(terms) >= max_terms:
            break
    return terms


def bias_text(sample: dict, max_terms: int = 10, template: str = "Vocabulary: {terms}.") -> str | None:
    if max_terms <= 0:
        return None
    terms = bias_terms(sample, max_terms)
    return template.format(terms=", ".join(terms)) if terms else None
