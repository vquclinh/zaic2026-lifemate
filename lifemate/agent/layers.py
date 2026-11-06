"""Round 13: three LLM layers around the agent, no training, each behind its own switch (all off by default).

1. Self-correction rewrite (agent.self_correct). Spoken requests often take something back mid-sentence ("đặt sáu
   giờ, à không, sáu rưỡi", "nhắn cho Vinh, ấy nhầm, cho Khang", "tắt đèn đi, à thôi, tắt quạt"). Round 12 found no
   safe text rule for them: the meaning decides what is withdrawn. When the 1-best transcript has a correction
   marker (`needs_rewrite`), the LLM rewrites it into the final request only (`rewrite_messages`, one constrained
   JSON field), and the rewrite is shown as hypothesis 1 of the N-best list, the original hypotheses after it. An
   unchanged rewrite changes nothing. The role is `agent.self_correct_role` (default "rewrite": no adapter, so the
   base model, which was not fine-tuned away from following new instructions).

2. Item check (agent.item_check). Before a write whose ID argument was picked from a listing that holds 2 or more
   items of that kind (same ID prefix), the LLM answers a multiple-choice question: which listed item does the
   final request mean (`ItemCheck`). The question follows the conversation, so the model reads it with everything
   it has seen; the answer is constrained to the listed IDs. When it names another listed item, the call uses it.
   This is a second, focused look at one decision, not a vote (round 8 measured votes: no gain).

3. Retrieved examples (prompt.examples = k). The k train requests most similar to the final request (character
   n-gram TF-IDF cosine over their reference text) whose gold calls all use installed tools are shown before the
   final request, with their calls (`ExamplePool`). Demonstrations chosen by similarity to the input help more than
   fixed ones (Rubin et al., Learning to Retrieve Prompts for In-Context Learning, NAACL 2022). They carry the label
   conventions (wording of free-text values, when to read first, when to ask). The pool is the fit
   set only (eval/splits/train_fit_seen.txt): never a dev or unseen id, and never the request itself.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from ..io.catalog import ASK_TOOL, Catalog

# -- 1. self-correction rewrite ---------------------------------------------------------------------------------------
_FILLER = r"(?:à|ờ|ơ|ấy|á|ủa|ừ|ừm|ờm)"
_MARKERS = re.compile(
    rf"\b{_FILLER}\s*,?\s*(?:không|thôi|nhầm|lộn|quên|mà\s+thôi)\b"   # "à không", "ấy nhầm", "ờ mà thôi"
    r"|\bmà\s+thôi\b"                                                # "... mà thôi thôi"
    r"|\b(?:nói|đọc|ghi|giao|chọn|bấm)\s+(?:nhầm|lộn)\b"             # "anh nói nhầm"
    r"|\b(?:nhầm|lộn)\s*,"                                           # "nhầm, cái kia"
    r"|\bchứ\s+(?:không|hông|đâu)\s+phải\b"                           # "X chứ không phải Y"
    r"|\bkhông\s+phải\s+\S+(?:\s+\S+){0,3}\s+(?:đâu\s+)?mà\s+là\b",    # "không phải X mà là Y"
    re.IGNORECASE)


def needs_rewrite(text: str) -> bool:
    """True when the request has a self-correction marker.

    >>> needs_rewrite("Đặt báo thức sáu giờ, à không, sáu giờ rưỡi nha")
    True
    >>> needs_rewrite("Nhắn cho Vinh, ấy nhầm, cho Khang là tối nay họp")
    True
    >>> needs_rewrite("Hẹn khách ở quán Mộc, chứ không phải quán Sen")
    True
    >>> needs_rewrite("Chuyển cho chị Hạnh năm trăm nghìn nha")
    False
    >>> needs_rewrite("Mai có mưa không em")
    False
    """
    return bool(_MARKERS.search(text or ""))


REWRITE_SYSTEM = """The user's message is a Vietnamese voice request to a phone assistant, written down by speech recognition. While speaking, the user may take something back and say something else instead ("à không", "à thôi", "ấy nhầm", "lộn", "mà thôi", "chứ không phải", "không phải X mà là Y").

Rewrite it as the request the user finally wants:
- remove every part the user took back; put the new value in place of a corrected one;
- if something is withdrawn and nothing replaces it, leave it out; if everything is withdrawn, keep only what is still asked;
- a later word that points back ("phòng đó", "cái đó", "người đó") must point to what is still meant: write it out when the rewrite would make it unclear;
- keep every other word exactly as heard: names, numbers, times, places, the order and the speaking style; do not add, explain, translate or answer anything;
- if nothing is taken back, return the text unchanged.

Examples:
"Đặt báo thức sáu giờ, à không, sáu giờ rưỡi sáng mai nha." -> "Đặt báo thức sáu giờ rưỡi sáng mai nha."
"Nhắn cho Minh Khang, ấy nhầm, cho Quang Vinh là tối nay họp lớp." -> "Nhắn cho Quang Vinh là tối nay họp lớp."
"Tắt đèn phòng khách, à thôi, để đó, tắt quạt phòng ngủ thôi." -> "Tắt quạt phòng ngủ thôi."
"Mở nhạc đi... mà thôi khỏi, mấy giờ rồi em?" -> "Mấy giờ rồi em?"
"Hẹn chú Tư ở quán Mộc, chứ không phải quán Sen, lúc bảy giờ." -> "Hẹn chú Tư ở quán Mộc lúc bảy giờ."
"Còn quán đó mở cửa à không em?" -> "Còn quán đó mở cửa à không em?"

Answer with JSON: {"request": "<the final request>"}"""


def rewrite_schema(max_chars: int = 400) -> dict:
    return {"type": "object", "properties": {"request": {"type": "string", "maxLength": max_chars}},
            "required": ["request"], "additionalProperties": False}


def rewrite_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": text}]


def parse_rewrite(raw: str, original: str) -> str | None:
    """The rewritten request, or None when the output is unusable or says nothing new (empty, unchanged, or longer
    than the original: a rewrite only removes or replaces)."""
    try:
        obj = json.loads(raw or "")
    except (json.JSONDecodeError, TypeError):
        return None
    text = obj.get("request") if isinstance(obj, dict) else None
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    if not text or _norm(text) == _norm(original) or len(text) > len(original) + 20:
        return None
    return text


def _norm(text: str) -> str:
    return re.sub(r"[^\w]+", " ", (text or "").lower()).strip()


def rewritten_nbest(rewrite: str, nbest: list[str]) -> list[str]:
    """The N-best list shown to the agent: the rewrite first, then the original hypotheses (the prompt keeps as many
    as prompt.nbest allows, so the last original hypothesis is the one that drops out)."""
    return [rewrite] + [h for h in nbest if _norm(h) != _norm(rewrite)]


# -- 2. item check ------------------------------------------------------------------------------------------------------
def _prefix(value: str) -> str:
    return value.rsplit("_", 1)[0] if "_" in value else ""


def _short(item: dict, chars: int = 180) -> str:
    """One line per listed item: its scalar fields (nested lists and objects left out), cut to `chars`."""
    flat = {k: v for k, v in item.items() if k != "id" and isinstance(v, (str, int, float, bool)) and v != ""}
    text = json.dumps(flat, ensure_ascii=False)
    return text if len(text) <= chars else text[: chars - 1] + "…"


ITEM_QUESTION = ("Before {tool} is executed, check one argument. Which of these items does the user's final request "
                 "mean for {param}?\n{options}\nAnswer with JSON: {{\"id\": \"<the ID>\"}}")


class ItemCheck:
    """The item check of one sample. `listed(collection)` gives the items seen so far for a referenced collection
    (agent/rules.py Rules._listed: every listing of the app, from the history and this turn). `ask(messages, schema)`
    returns the raw text of the model's answer."""

    def __init__(self, catalog: Catalog, listed, ask, max_items: int = 12):
        self.catalog = catalog
        self.listed = listed
        self.ask = ask
        self.max_items = max_items

    def targets(self, call: dict) -> list[tuple[str, str, list[dict]]]:
        """(parameter, chosen ID, candidate items) for every ID argument of a write chosen among 2..max_items listed
        items of the same kind (same ID prefix, the chosen one among them)."""
        name = call.get("name", "")
        if name == ASK_TOOL or name not in self.catalog.tools or self.catalog.kind(name) != "write":
            return []
        args = call.get("arguments") or {}
        out = []
        for param, collection in self.catalog.ref_params(name).items():
            value = args.get(param)
            if not isinstance(value, str) or not _prefix(value):
                continue
            items = [i for i in self.listed(collection) if _prefix(str(i.get("id"))) == _prefix(value)]
            ids = [str(i.get("id")) for i in items]
            if value in ids and 2 <= len(items) <= self.max_items:
                out.append((param, value, items))
        return out

    def check(self, messages: list[dict], call: dict) -> tuple[dict, dict] | None:
        """(call to make, note for the log), or None when nothing was checked. `messages` ends with the proposed
        call as the last assistant message."""
        targets = self.targets(call)
        if not targets:
            return None
        args = dict(call.get("arguments") or {})
        notes = []
        for param, value, items in targets:
            ids = [str(i.get("id")) for i in items]
            options = "\n".join(f"- {i.get('id')}: {_short(i)}" for i in items)
            question = ITEM_QUESTION.format(tool=call["name"], param=param, options=options)
            schema = {"type": "object", "properties": {"id": {"enum": ids}}, "required": ["id"],
                      "additionalProperties": False}
            raw = self.ask(list(messages) + [{"role": "user", "content": question}], schema)
            try:
                answer = json.loads(raw or "").get("id")
            except (json.JSONDecodeError, AttributeError):
                answer = None
            notes.append({"param": param, "chosen": value, "answer": answer, "options": len(ids)})
            if answer in ids and answer != value:
                args[param] = answer
        new = {"name": call["name"], "arguments": args}
        return new, {"checked": notes, "changed": new["arguments"] != (call.get("arguments") or {})}


# -- 3. retrieved examples --------------------------------------------------------------------------------------------
def _grams(text: str, n: int = 4) -> Counter:
    t = " " + _norm(text) + " "
    return Counter(t[i:i + n] for i in range(max(len(t) - n + 1, 0)))


class ExamplePool:
    """Train requests with their reference text and gold calls, searched by character 4-gram TF-IDF cosine."""

    def __init__(self, rows: list[dict]):
        self.rows = rows  # {"id", "text", "calls"}
        grams = [_grams(r["text"]) for r in rows]
        df = Counter(g for c in grams for g in c)
        n = max(len(rows), 1)
        self.idf = {g: math.log((1 + n) / (1 + d)) + 1.0 for g, d in df.items()}
        self.vectors = [self._vector(c) for c in grams]

    def _vector(self, grams: Counter) -> dict:
        v = {g: (1 + math.log(c)) * self.idf.get(g, 0.0) for g, c in grams.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    @classmethod
    def from_split(cls, split, ids: list[str]) -> ExamplePool:
        """`split`: lifemate.io.dataset.Split of the train data; `ids`: the requests allowed in the pool."""
        by_id = split.by_id()
        rows = []
        for sid in ids:
            s = by_id.get(sid)
            if not s or not s.get("audio_text"):
                continue
            calls = (s.get("label") or {}).get("tool_calls") or []
            rows.append({"id": sid, "text": s["audio_text"],
                         "calls": [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in calls]})
        return cls(rows)

    def nearest(self, text: str, installed_tools: set[str], k: int, exclude: str | None = None) -> list[dict]:
        """The k most similar requests whose calls (at least one) all use installed tools."""
        if k <= 0 or not self.rows:
            return []
        q = self._vector(_grams(text))
        scored = []
        for row, vec in zip(self.rows, self.vectors):
            if row["id"] == exclude or not row["calls"]:
                continue
            if any(c["name"] not in installed_tools for c in row["calls"]):
                continue
            small, big = (q, vec) if len(q) < len(vec) else (vec, q)
            scored.append((sum(x * big.get(g, 0.0) for g, x in small.items()), row))
        scored.sort(key=lambda p: -p[0])
        return [dict(row, similarity=round(s, 4)) for s, row in scored[:k] if s > 0]


def render_examples(examples: list[dict], chars: int = 500) -> str:
    """The prompt section with the examples ("" when there is none)."""
    if not examples:
        return ""
    lines = [("# Similar requests from other users and the calls that handled them (their IDs, dates and results "
              "belong to other phones: never copy them, read this phone's own data)")]
    for e in examples:
        calls = "; ".join(f"{c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}" for c in e["calls"])
        if len(calls) > chars:
            calls = calls[: chars - 1] + "…"
        lines.append(f"- Request: {e['text']}\n  Calls: {calls}")
    return "\n".join(lines)
