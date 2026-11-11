"""Value swaps (round 24, rank 3 of the research doc): train requests whose names are replaced by other names of
the same kind, so GRPO sees real requests the policy does not already answer by heart.

Round 9 trained GRPO on real train requests (and renamed worlds of them), and the policy got almost all of them right
(about 0.98): GRPO learns only from requests whose sampled answers score differently. Here a name the person says
(a contact, a note title, a song, a restaurant, ...) is replaced by a name of the same field taken from another train
sample, everywhere at once: the recogniser's transcripts (every hypothesis, history turns included), the reference
text, the history (texts, calls, results), the gold calls and results, and the app state. Only names the recogniser
heard right are swapped (the name is in the final 1-best transcript): a misheard name has no audio for the new name.

A name is swapped only when
- it is the `name` / `title` of an item of a free-text field (SWAP_FIELDS: people, notes, tasks, events, songs,
  places, ...; not devices, rooms or accounts, whose names other fields repeat);
- it has no digit, 2 to 40 characters and at most 5 words, and appears as whole words in the final 1-best
  transcript and in the gold label (calls or results);
- the new name comes from the same field (for contacts, of the same relation; for chats, of the same type: group or
  direct), has the same shape (as many words, each capitalised the same way, both with or both without Vietnamese
  letters), appears nowhere in the sample, its state or its transcripts, and neither name holds the other.
Matching is case-insensitive on whole words; each replaced word keeps the case form of the word it replaces (a
recogniser that wrote "lan" for "Lan" writes "hằng" for "Hằng").
The copy is then checked like every synthetic sample (lifemate/synth/augment.py replay): the gold calls run on the
new state and every result must equal the swapped source result, otherwise the copy is dropped.
"""
from __future__ import annotations

import copy
import json
import random
import re

# (app, collection, field) whose values are names a person says and nothing else repeats
SWAP_FIELDS = frozenset({
    ("contacts", "contacts", "name"), ("chat_ott", "chats", "name"), ("banking", "beneficiaries", "name"),
    ("calendar", "events", "title"), ("notes", "notes", "title"), ("tasks", "tasks", "title"),
    ("food_delivery", "restaurants", "name"), ("music", "tracks", "title"), ("music", "playlists", "name"),
    ("maps", "places", "name"), ("video_meeting", "meetings", "title"), ("podcast_radio", "shows", "name"),
    ("podcast_radio", "stations", "name"), ("learning", "courses", "name"), ("library", "books", "title"),
    ("shopping_list", "items", "name"), ("package_tracking", "shipments", "name"),
    ("household_chores", "chores", "name"), ("subscriptions", "subscriptions", "name"),
})
SKIP_KEYS = frozenset({"id", "audio", "source_id", "carrier_id", "_meta"})
_DIGIT = re.compile(r"\d")


# a name is only swapped with names of items alike in this field (a mother's name for a mother's)
SUBKIND = {("contacts", "contacts"): "relation", ("chat_ott", "chats"): "type"}


def field_values(state: dict):
    """(kind, value) of every swappable name in a state; kind = (app, collection, field, sub-kind)."""
    for app, app_state in state.items():
        if app == "_meta" or not isinstance(app_state, dict):
            continue
        for coll, items in app_state.items():
            if isinstance(items, dict):
                items = list(items.values())
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                for fld in ("name", "title"):
                    v = it.get(fld)
                    if (app, coll, fld) in SWAP_FIELDS and isinstance(v, str) and v.strip():
                        sub = SUBKIND.get((app, coll))
                        yield (app, coll, fld, str(it.get(sub) or "").lower() if sub else ""), v.strip()


def good_name(value: str) -> bool:
    return 2 <= len(value) <= 40 and len(value.split()) <= 5 and not _DIGIT.search(value) and bool(re.search(r"\w", value))


def _pattern(value: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(value) + r"(?!\w)", re.IGNORECASE)


def has_word(text: str, value: str) -> bool:
    """`value` appears in `text` as whole words, ignoring case.

    >>> has_word("Nhắn cho Lan Anh nhé", "lan anh"), has_word("lan can", "Lan Anh"), has_word("Lanh", "lan")
    (True, False, False)
    """
    return bool(_pattern(value).search(text or ""))


def _word_case(found: str, new: str) -> str:
    if found.islower():
        return new.lower()
    if found.isupper() and len(found) > 1:
        return new.upper()
    return new


def _cased(found: str, old: str, new: str) -> str:
    if found == old:
        return new
    fw, nw = found.split(), new.split()
    if len(fw) == len(nw):
        return " ".join(_word_case(f, n) for f, n in zip(fw, nw))
    return _word_case(found, new)


def swap_text(text: str, old: str, new: str) -> str:
    """Whole-word, case-insensitive replacement; each replaced word keeps the case form of the word it replaces.

    >>> swap_text("Gọi Lan Anh đi, lan anh đang chờ, LAN ANH ơi, lan Anh", "Lan Anh", "Hằng Nga")
    'Gọi Hằng Nga đi, hằng nga đang chờ, HẰNG NGA ơi, hằng Nga'
    """
    return _pattern(old).sub(lambda m: _cased(m.group(0), old, new), text)


_VI = re.compile(r"[^\x00-\x7f]")


def shape(value: str) -> tuple:
    """Word count, capitalisation of each word and whether it has Vietnamese letters.

    >>> shape("Bác Ba") == shape("Chú Tư"), shape("Bác Ba") == shape("Nathan Reed"), shape("đi chợ") == shape("Đi chợ")
    (True, False, False)
    """
    return tuple(w[:1].isupper() for w in value.split()), bool(_VI.search(value))


def swap_all(obj, pairs: list[tuple[str, str]], key: str | None = None):
    """`obj` with every (old, new) pair swapped in its strings (dict keys and SKIP_KEYS values are left alone)."""
    if key in SKIP_KEYS:
        return copy.deepcopy(obj)
    if isinstance(obj, str):
        for old, new in pairs:
            obj = swap_text(obj, old, new)
        return obj
    if isinstance(obj, list):
        return [swap_all(x, pairs, key) for x in obj]
    if isinstance(obj, dict):
        return {k: swap_all(v, pairs, k) for k, v in obj.items()}
    return obj


def value_pool(states) -> dict:
    """{kind: sorted distinct good names} over `states` (training samples only)."""
    pool: dict = {}
    for state in states:
        for kind, v in field_values(state):
            if good_name(v):
                pool.setdefault(kind, set()).add(v)
    return {k: sorted(v) for k, v in pool.items()}


def _text_of(*objs) -> str:
    return json.dumps(objs, ensure_ascii=False)


def plan_swaps(sample: dict, state: dict, transcripts: dict, pool: dict, rng: random.Random,
               max_swaps: int = 3) -> list[tuple[str, str]]:
    """(old, new) names to swap in one copy of `sample`; [] when none qualifies."""
    final = ((transcripts or {}).get("final_nbest") or [""])[0]
    label = _text_of(sample.get("label") or {})
    everything = _text_of(sample, {k: v for k, v in state.items() if k != "_meta"}, transcripts).lower()
    seen, options = set(), []
    for kind, v in field_values(state):
        key = v.lower()
        if key in seen or not good_name(v) or not has_word(final, v) or not has_word(label, v):
            continue
        seen.add(key)
        options.append((kind, v))
    rng.shuffle(options)
    pairs: list[tuple[str, str]] = []
    used = set()
    for kind, old in options[:max_swaps]:
        olds = old.lower()
        if any(olds in o.lower() or o.lower() in olds for o, _ in pairs):
            continue  # one name inside another: their swaps would overlap
        cands = [v for v in pool.get(kind, []) if shape(v) == shape(old) and v.lower() not in used
                 and v.lower() not in everything and olds not in v.lower() and v.lower() not in olds]
        if not cands:
            continue
        new = rng.choice(cands)
        used.add(new.lower())
        pairs.append((old, new))
    return pairs


def swapped_copy(sample: dict, state: dict, transcripts: dict | None, pairs: list[tuple[str, str]]):
    """(sample, state, transcripts) with `pairs` swapped everywhere; ids and audio paths unchanged."""
    meta = state.get("_meta")
    new_state = swap_all({k: v for k, v in state.items() if k != "_meta"}, pairs)
    if meta is not None:
        new_state["_meta"] = copy.deepcopy(meta)
    new_tr = None if transcripts is None else {k: (swap_all(v, pairs) if k in ("final_nbest", "history") else v)
                                               for k, v in transcripts.items()}
    return swap_all(sample, pairs), new_state, new_tr
