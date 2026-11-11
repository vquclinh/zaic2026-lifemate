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
Round 24b (--args of scripts/make_value_swap.py) also swaps free text the person says that a gold call copies but
that is not an item name (ARG_FIELDS: a reminder's content, a new note's title, a search query, a province, ...): the
kind is the (tool, argument) and new values come from the same argument of other training calls. Such a value must
be Vietnamese words, have two words or more or be one capitalised word (a single common word such as "nhà" is said in
many other places), and appear once in the final 1-best transcript.
The copy is then checked like every synthetic sample (lifemate/synth/augment.py replay): the gold calls run on the
new state and every result must equal the swapped source result, otherwise the copy is dropped.
"""
from __future__ import annotations

import copy
import json
import random
import re
import unicodedata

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


# (tool, argument) whose string values are free text the person says (round 24b); not rooms, modes, units, currencies
# or channels, whose values come from fixed lists
ARG_FIELDS = frozenset({
    ("contacts.search", "query"), ("reminders.create", "content"), ("notes.create", "title"),
    ("notes.create", "content"), ("notes.append", "content"), ("tasks.add", "title"), ("calendar.create_event", "title"),
    ("calendar.create_event", "location"), ("email.create_draft", "subject"), ("email.create_draft", "body"),
    ("email.send", "subject"), ("email.send", "body"), ("email.reply", "body"), ("sms.send", "content"),
    ("chat_ott.send_message", "content"), ("banking.transfer", "note"), ("ewallet.transfer", "note"),
    ("news.search", "query"), ("news.headlines", "topic"), ("podcast_radio.search", "query"), ("library.search", "query"),
    ("maps.search_place", "query"), ("maps.search_place", "near"), ("maps.get_route", "origin"),
    ("maps.get_route", "destination"), ("maps.save_place", "label"), ("ride_hailing.book", "pickup"),
    ("ride_hailing.book", "dropoff"), ("ride_hailing.get_quotes", "pickup"), ("ride_hailing.get_quotes", "dropoff"),
    ("flights.search", "origin"), ("flights.search", "destination"), ("weather.get_forecast", "location"),
    ("weather.get_current", "location"), ("lottery.check_ticket", "province"), ("lottery.get_results", "province"),
    ("loyalty.get_points", "program"), ("loyalty.redeem", "program"), ("loyalty.list_vouchers", "merchant"),
    ("gold_price.get_price", "type"), ("fuel_price.get_price", "type"), ("fitness.log_workout", "type"),
    ("household_chores.assign", "assignee"), ("medication.add", "name"), ("shopping_list.add", "name"),
    ("door_lock.grant_guest_code", "label"), ("alarm.create", "label"), ("home_automation.create_rule", "title"),
    ("food_delivery.place_order", "address"),
})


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


def good_arg(value: str) -> bool:
    """A free-text argument value worth swapping: a good name of Vietnamese words (foreign words in these fields mix
    people, places and brands), two words or more or one capitalised word.

    >>> good_arg("mua sữa tươi"), good_arg("Đà Lạt"), good_arg("Kuala Lumpur"), good_arg("nhà")
    (True, True, False, False)
    """
    return good_name(value) and (len(value.split()) >= 2 or value[:1].isupper()) and \
        all(vi_word(w) for w in value.split())


def call_values(sample: dict):
    """(kind, value) of every ARG_FIELDS string argument in the gold calls and the history calls of `sample`;
    kind = ("arg", tool, argument, "")."""
    calls = list((sample.get("label") or {}).get("tool_calls") or [])
    for turn in sample.get("history") or []:
        calls += turn.get("tool_calls") or []
    for c in calls:
        for k, v in (c.get("arguments") or {}).items():
            if (c.get("name"), k) in ARG_FIELDS and isinstance(v, str) and v.strip():
                yield ("arg", c["name"], k, ""), v.strip()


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


_SYLLABLE = re.compile(r"(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnptiouy])?")


def vi_word(word: str) -> bool:
    """`word` reads as one Vietnamese syllable (tone marks and vowel marks ignored).

    >>> [vi_word(w) for w in ("Minh", "nghiêng", "Đức", "Lucas", "Felix", "Olivia")]
    [True, True, True, False, False, False]
    """
    bare = "".join(ch for ch in unicodedata.normalize("NFD", word.lower().strip(".,!?")) if not unicodedata.combining(ch))
    return bool(_SYLLABLE.fullmatch(bare))


def shape(value: str, strict: bool = False) -> tuple:
    """Word count, capitalisation of each word and whether it has Vietnamese letters; strict (round 24b) also
    whether every word is a Vietnamese syllable ("Minh" and "Lucas" both have no Vietnamese letter).

    >>> shape("Bác Ba") == shape("Chú Tư"), shape("Bác Ba") == shape("Nathan Reed"), shape("đi chợ") == shape("Đi chợ")
    (True, False, False)
    >>> shape("Minh") == shape("Lucas"), shape("Minh", True) == shape("Lucas", True)
    (True, False)
    """
    base = tuple(w[:1].isupper() for w in value.split()), bool(_VI.search(value))
    return (*base, all(vi_word(w) for w in value.split())) if strict else base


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


def value_pool(states, samples=()) -> dict:
    """{kind: sorted distinct good names} over `states` (and the call arguments of `samples`; training only)."""
    pool: dict = {}
    for state in states:
        for kind, v in field_values(state):
            if good_name(v):
                pool.setdefault(kind, set()).add(v)
    for sample in samples:
        for kind, v in call_values(sample):
            if good_arg(v):
                pool.setdefault(kind, set()).add(v)
    return {k: sorted(v) for k, v in pool.items()}


def _text_of(*objs) -> str:
    return json.dumps(objs, ensure_ascii=False)


def plan_swaps(sample: dict, state: dict, transcripts: dict, pool: dict, rng: random.Random,
               max_swaps: int = 3, kinds: str = "names") -> list[tuple[str, str]]:
    """(old, new) names to swap in one copy of `sample`; [] when none qualifies. kinds: "names" (item names of the
    state, rounds 24 draws 1-2), "args" (free-text call arguments only) or "both"."""
    final = ((transcripts or {}).get("final_nbest") or [""])[0]
    label = _text_of(sample.get("label") or {})
    everything = _text_of(sample, {k: v for k, v in state.items() if k != "_meta"}, transcripts).lower()
    seen, options = set(), []
    found = []
    if kinds in ("names", "both"):
        found += [(kind, v) for kind, v in field_values(state) if good_name(v)]
    if kinds in ("args", "both"):
        found += [(kind, v) for kind, v in call_values(sample)
                  if good_arg(v) and len(_pattern(v).findall(final)) == 1]
    for kind, v in found:
        key = v.lower()
        if key in seen or not has_word(final, v) or not has_word(label, v):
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
        strict = kinds != "names"
        cands = [v for v in pool.get(kind, []) if shape(v, strict) == shape(old, strict) and v.lower() not in used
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


def signature(sample: dict, state: dict) -> str:
    """What a copy changes: the request without its ids and bookkeeping, and the app state without _meta."""
    keep = {k: v for k, v in sample.items() if k not in ("id", "source_id", "synth", "audio")}
    return json.dumps([keep, {k: v for k, v in state.items() if k != "_meta"}], sort_keys=True, ensure_ascii=False)
