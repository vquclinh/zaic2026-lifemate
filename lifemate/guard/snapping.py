"""Name snapping: an exact-match text argument that is close to a value the phone already knows is replaced by that
value (round-2 review, recognition stream).

Speech recognition gets names wrong more than anything else (DSTC11 speech-aware DST: taxi destination 54.5% slot
error; proper-noun post-processing with a Levenshtein ratio lifted JGA from 26.2 to 34.1; OLISIA, rank 1, corrected
nouns against the agent's own turns). Here the known values are the strings the phone has shown: tool results in the
history and in this turn, arguments of earlier calls, and the user profile. The request transcript is not a source:
it is the noisy side.

A value is snapped when it is not itself a known value and exactly one known value of a similar length is close to
it (character ratio on text without tone marks and case). Values with digits and upper-case codes are left alone,
like in the ground check. Snapping applies only to the free exact-match parameters of guard/grounding.py.

Calibration on train (eval/calibrate_guards.py --snap): see docs/architecture_v2.md.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from ..io.catalog import Catalog
from .grounding import fold, grounded_params, words

MAX_WORDS = 8
MAX_CHARS = 80


def _checked(value) -> bool:
    """Short names and phrases only: no digits, no upper-case codes, no e-mail addresses or links."""
    return isinstance(value, str) and bool(value.strip()) and not any(ch.isdigit() for ch in value) \
        and value != value.upper() and "@" not in value and "://" not in value


class Snapper:
    def __init__(self, min_ratio: float = 0.85, margin: float = 0.05):
        self.min_ratio = min_ratio
        self.margin = margin
        self.known: dict[str, set[str]] = {}  # folded text -> original spellings

    def add(self, obj) -> None:
        """Adds every short string inside a tool result, an argument dict or a profile."""
        if isinstance(obj, str):
            if _checked(obj) and len(obj) <= MAX_CHARS and len(words(obj)) <= MAX_WORDS:
                self.known.setdefault(" ".join(words(obj)), set()).add(obj.strip())
        elif isinstance(obj, dict):
            for value in obj.values():
                self.add(value)
        elif isinstance(obj, list):
            for value in obj:
                self.add(value)

    def snap(self, value) -> str | None:
        """The known value to use instead of `value`, or None to keep it."""
        if not _checked(value):
            return None
        key = " ".join(words(value))
        if not key:
            return None
        if key in self.known:  # known up to tone marks and case: use the spelling the phone shows
            spellings = self.known[key]
            if value.strip() in spellings or len(spellings) != 1:
                return None
            return next(iter(spellings))
        n = len(key.split())
        scored = sorted(((SequenceMatcher(None, key, k).ratio(), k) for k in self.known
                         if abs(len(k.split()) - n) <= 1), reverse=True)
        if not scored or scored[0][0] < self.min_ratio:
            return None
        if len(scored) > 1 and scored[0][0] - scored[1][0] < self.margin:
            return None
        spellings = self.known[scored[0][1]]
        return next(iter(spellings)) if len(spellings) == 1 else None

    def snap_call(self, catalog: Catalog, call: dict) -> tuple[dict, dict]:
        """The call with snapped arguments, and {param: (old, new)} for the log."""
        args = dict(call.get("arguments") or {})
        changed = {}
        for param in grounded_params(catalog, call.get("name", "")):
            new = self.snap(args.get(param))
            if new is not None:
                changed[param] = (args[param], new)
                args[param] = new
        return ({**call, "arguments": args} if changed else call), changed

    @classmethod
    def from_sample(cls, sample: dict, min_ratio: float = 0.85, margin: float = 0.05) -> "Snapper":
        s = cls(min_ratio, margin)
        for turn in sample.get("history") or []:
            for call in turn.get("tool_calls") or []:
                s.add(call.get("arguments") or {})
            s.add(turn.get("tool_results") or [])
        s.add((sample.get("context") or {}).get("user_profile") or {})
        return s


__all__ = ["Snapper", "fold"]
