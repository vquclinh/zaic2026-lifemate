"""Grounding of exact-match text arguments (upgrade U4c of the architecture review).

In train gold, 327 exact-match string arguments (names, search queries, program names) are copied from the final
spoken request and 68 more from the history; a recognition error or a paraphrase there loses the whole call. The
soft check `ground` flags a text argument whose words appear nowhere in what the model was shown: the N-best list,
the history (transcripts and tool results) and this turn's results. Words are compared without tone marks and case,
so "Nguyen Van An" is grounded by "nguyễn văn an". Values with digits (phone numbers, amounts) and upper-case codes
(USD, HAN, TP.HCM) are not checked: speech gives them as words ("đô la Mỹ", "Hà Nội") that the model normalises.

Calibration on train with reference transcripts (eval/calibrate_guards.py --grounding): of about 640 checked gold
values, 6 trip the check (a title such as "Cô giáo Mai" for a spoken "cô Mai"); the model can insist on them.
"""
from __future__ import annotations

import re
import unicodedata

from ..io.catalog import Catalog
from ..llm.grammar import string_pattern

_WORD = re.compile(r"\w+", re.UNICODE)


def fold(text: str) -> str:
    """Lowercase, without Vietnamese tone and vowel marks (đ -> d)."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def words(text: str) -> list[str]:
    return _WORD.findall(fold(text))


def grounded_params(catalog: Catalog, name: str) -> list[str]:
    """Free string parameters scored by exact match: no enum or const, no ID reference, no fuzzy matching, no
    date/time shape."""
    out = []
    for p in catalog.params(name):
        spec = p.spec
        if spec.get("type") != "string" or "enum" in spec or "const" in spec or p.ref or p.fuzzy:
            continue
        if string_pattern(spec):
            continue
        out.append(p.name)
    return out


class Grounding:
    def __init__(self, texts: list[str] | None = None):
        self.vocab: set[str] = set()
        for text in texts or []:
            self.add(text)

    def add(self, obj) -> None:
        """Adds the words of a text, or of every string inside a tool result."""
        if isinstance(obj, str):
            self.vocab.update(words(obj))
        elif isinstance(obj, dict):
            for key, value in obj.items():
                self.add(key)
                self.add(value)
        elif isinstance(obj, list):
            for value in obj:
                self.add(value)

    def missing(self, value) -> list[str]:
        """Words of `value` never seen; empty when the value is grounded or not checked (non-text, digits)."""
        if not isinstance(value, str) or any(ch.isdigit() for ch in value) or value == value.upper():
            return []
        return [w for w in words(value) if w not in self.vocab]

    @classmethod
    def from_sample(cls, sample: dict, history_transcripts: dict[int, str], final_nbest: list[str]) -> "Grounding":
        g = cls(list(final_nbest) + list(history_transcripts.values()))
        for turn in sample.get("history") or []:
            g.add(turn.get("text") or "")
            for call in turn.get("tool_calls") or []:
                g.add(call.get("arguments") or {})
            g.add(turn.get("tool_results") or [])
        profile = (sample.get("context") or {}).get("user_profile") or {}
        g.add(profile)
        return g
