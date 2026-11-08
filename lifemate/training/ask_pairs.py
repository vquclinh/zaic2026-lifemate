"""Round 16, step 2c: counterfactual "ask" twins of SFT trajectories.

The agent under-asks: on dev and unseen most missed sys.ask_missing_info calls come after a read whose list holds
the item the user named, and the model picks one ID although the request cannot tell which one. Gold asks in that
situation (train: 66 of the 68 replies with two or more exactly matching names). Training data rarely shows the
contrast, because the same request almost never comes with both a unique and an ambiguous result.

A twin is made from a trajectory that reads a list, picks one item by its name or title, and writes with its ID as
the last write of the turn: a second item with the same name (and everything else the request could use) is put
into that list, the trajectory is cut after the read results, and the next action becomes
sys.ask_missing_info(tool_name = the write tool, params = [the ID parameter]). Only that ask is a training target:
the plan and the earlier actions are those of the original trajectory, which stays in the mixture with its own
targets, so the two rows differ only in the list and in the decision (counterfactual data augmentation: Kaushik et
al., ICLR 2020; minimal contrast pairs: Gardner et al., Findings of EMNLP 2020).

Exclusions keep the gold answer an ask: requests that address several items ("hết", "tất cả", ...), choose by rank
("nhất", "đầu tiên", ...), name the item's ID or a field the twin changes; IDs already in the history; IDs that are
not prefix_digits; an item whose name does not appear in the request (the choice was not by name); a write that
reuses the ID of an earlier write of the turn.
"""
from __future__ import annotations

import copy
import json
import random
import re
import unicodedata

from ..agent.actions import STOP, parse_action
from ..io.catalog import ASK_TOOL
from ..prompt.builder import action_text
from ..prompt.history import dumps
from .thoughts import THOUGHT_CHARS, clean_thought, first_action, kind_of, tool_kinds, with_thought_rules

LABEL_KEYS = ("name", "title", "label", "content")
CHANGED_KEYS = ("phone", "phone_number", "account_number", "email")  # the twin gets other values for these
SEVERAL = ("hết", "tất cả", "toàn bộ", "mọi ", "các ", "những ", "mấy ", "từng ", "cả hai", "cả ba", "nhất",
           "đầu tiên", "cuối cùng", "thứ nhất", "thứ hai", "gần đây nhất", "vừa rồi", "mới nhất")
_ID = re.compile(r"^(?P<prefix>[a-z]+_)(?P<digits>\d+)$")


def fold(text: str) -> str:
    """Lowercase, no Vietnamese accents (đ -> d), single spaces: the matching the search tools themselves use."""
    text = unicodedata.normalize("NFD", str(text).lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"\w+", text))


def has(phrase: str, text: str) -> bool:
    """`phrase` occurs in `text` as whole words, after fold() of both."""
    phrase, text = fold(phrase), fold(text)
    return bool(phrase) and f" {phrase} " in f" {text} "


def _result(message: dict):
    content = message.get("content") or ""
    if message.get("role") == "user" and content.startswith("Result: "):
        content = content[len("Result: "):]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def _lists(result) -> list[list]:
    """The lists of dict items with an "id" in a tool result (top level and one level down)."""
    out = []
    if isinstance(result, dict):
        for v in result.values():
            if isinstance(v, list) and v and all(isinstance(x, dict) and "id" in x for x in v):
                out.append(v)
            elif isinstance(v, dict):
                out += [w for w in v.values()
                        if isinstance(w, list) and w and all(isinstance(x, dict) and "id" in x for x in w)]
    return out


def label_of(item: dict) -> tuple[str, str] | None:
    for key in LABEL_KEYS:
        if isinstance(item.get(key), str) and item[key].strip():
            return key, item[key]
    return None


def new_id(old: str, taken: set[str], rng: random.Random) -> str | None:
    """An unused ID in the style of `old`: the next number with the same width for short (sequential) IDs, a random
    number of the same length for long (random) ones."""
    m = _ID.match(old)
    if not m:
        return None
    prefix, digits = m.group("prefix"), m.group("digits")
    if len(digits) <= 2:
        used = [int(_ID.match(t).group("digits")) for t in taken if _ID.match(t) and t.startswith(prefix)]
        n = max(used + [int(digits)]) + 1
        return f"{prefix}{n:0{len(digits)}d}"
    for _ in range(100):
        cand = f"{prefix}{rng.randrange(10 ** (len(digits) - 1), 10 ** len(digits))}"
        if cand not in taken:
            return cand
    return None


def _changed(value: str, rng: random.Random) -> str:
    """The same kind of value with its last three digits (or characters) replaced."""
    if re.fullmatch(r"\d{6,}", value):
        return value[:-3] + f"{rng.randrange(1000):03d}"
    if "@" in value:
        user, _, host = value.partition("@")
        return f"{user}{rng.randrange(2, 99)}@{host}"
    return value


def request_text(row: dict) -> str:
    """The plan's clean request when the trajectory has a plan, else the user message."""
    messages = row["messages"]
    if row.get("plan"):
        try:
            return json.loads(messages[first_action(row) - 1].get("content") or "{}").get("request") or ""
        except json.JSONDecodeError:
            pass
    return messages[1].get("content") or ""


ASK_THOUGHTS = (
    "{n} results match '{label}' and the request does not say which one, so ask for {param}.",
    "There are {n} items named '{label}'; nothing in the request tells them apart, so {param} is unknown: ask.",
    "'{label}' matches {n} results with no detail to choose between them; ask which {param} is meant.",
)


def ask_thought(n: int, label: str, param: str, rng: random.Random | None = None) -> str:
    template = ASK_THOUGHTS[rng.randrange(len(ASK_THOUGHTS)) if rng else 0]
    return clean_thought(template.format(n=n, label=label, param=param), THOUGHT_CHARS)


def candidates(row: dict) -> list[dict]:
    """The twin points of a trajectory: {"write": message index, "param", "id", "read": message index of the result,
    "label": (key, text)}."""
    messages = row["messages"]
    kinds = tool_kinds(messages[0].get("content") or "")
    request = request_text(row)
    if not fold(request) or any(has(w, request) for w in SEVERAL):
        return []
    history = messages[1].get("content") or ""
    start = first_action(row)
    writes = [i for i in range(start, len(messages)) if messages[i].get("role") == "assistant"
              and (a := parse_action(messages[i].get("content") or "")).kind not in ("invalid", STOP)
              and a.name != ASK_TOOL and kind_of(a.name, kinds) == "write"]
    if not writes or parse_action(messages[-1].get("content") or "").name == ASK_TOOL:
        return []
    last = writes[-1]
    action = parse_action(messages[last]["content"])
    earlier_ids = set()
    for i in writes[:-1]:
        earlier_ids |= {v for v in (parse_action(messages[i]["content"]).arguments or {}).values() if isinstance(v, str)}
    out = []
    for param, value in (action.arguments or {}).items():
        if not isinstance(value, str) or not _ID.match(value) or value in history or value in earlier_ids:
            continue
        if has(value, request):
            continue
        for j in range(start, last):
            if messages[j].get("role") not in ("tool", "user"):
                continue
            for items in _lists(_result(messages[j])):
                item = next((x for x in items if x.get("id") == value), None)
                if item is None:
                    continue
                label = label_of(item)
                if not label or not has(label[1], request):
                    continue
                if any(isinstance(item.get(k), str) and has(item[k], request) for k in CHANGED_KEYS):
                    continue
                out.append({"write": last, "param": param, "id": value, "read": j, "label": label})
    return out


def make_twin(row: dict, point: dict, rng: random.Random, thought: bool) -> dict | None:
    """The ask twin of `row` at `point` (a dict of `candidates`), or None when no unused ID can be made."""
    messages = [dict(m) for m in row["messages"]]
    result = _result(messages[point["read"]])
    taken = {t for m in row["messages"] for t in re.findall(r"\b([a-z]+_\d+)\b", m.get("content") or "")}
    twin_id = new_id(point["id"], taken, rng)
    if twin_id is None:
        return None
    for items in _lists(result):
        idx = next((k for k, x in enumerate(items) if x.get("id") == point["id"]), None)
        if idx is None:
            continue
        twin = copy.deepcopy(items[idx])
        twin["id"] = twin_id
        for key in CHANGED_KEYS:
            if isinstance(twin.get(key), str):
                twin[key] = _changed(twin[key], rng)
        items.insert(rng.randrange(len(items) + 1), twin)
        same = sum(1 for x in items if label_of(x) and fold(label_of(x)[1]) == fold(point["label"][1]))
        break
    else:
        return None
    prefix = "Result: " if messages[point["read"]].get("role") == "user" else ""
    messages[point["read"]] = {"role": messages[point["read"]]["role"], "content": prefix + dumps(result)}
    write = parse_action(messages[point["write"]]["content"])
    ask = action_text(ASK_TOOL, {"tool_name": write.name, "params": [point["param"]]},
                      ask_thought(same, point["label"][1], point["param"], rng) if thought else None)
    messages = messages[:point["write"]] + [{"role": "assistant", "content": ask}]
    if thought:
        messages[0] = {**messages[0], "content": with_thought_rules(messages[0].get("content") or "")}
    out = {k: v for k, v in row.items() if not k.startswith("_")}
    out.update({"id": f"{row['id']}~ask", "messages": messages, "targets": [len(messages) - 1], "asked": True,
                "twin_of": row["id"], "twin": {"param": point["param"], "id": point["id"], "new_id": twin_id,
                                               "label": point["label"][1], "matches": same}})
    for key in ("calls", "score", "f1", "hash_ok", "thoughts", "helpers"):
        out.pop(key, None)
    return out
