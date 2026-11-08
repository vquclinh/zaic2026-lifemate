"""Parsing the model's output into one action: a tool call, an internal helper call, or stop."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

STOP = "stop"
INTERNAL_PREFIX = "local."


@dataclass
class Action:
    kind: str  # "call" | "internal" | "stop" | "invalid"
    name: str = ""
    arguments: dict = field(default_factory=dict)
    thought: str | None = None
    raw: str = ""
    error: str | None = None

    @property
    def call(self) -> dict:
        return {"name": self.name, "arguments": self.arguments}


def canonical_call(call: dict) -> str:
    """Order-independent text of a call, used to detect duplicates and to vote."""
    return json.dumps({"name": call.get("name"), "arguments": call.get("arguments") or {}}, sort_keys=True,
                      ensure_ascii=False)


def _first_json_object(text: str):
    """The first balanced {...} block of `text` that parses as JSON."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_action(text: str) -> Action:
    raw = text or ""
    body = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    body = body.replace("<tool_call>", "").replace("</tool_call>", "")
    obj = _first_json_object(body)
    if obj is None:
        if not body.strip():
            return Action(kind=STOP, name=STOP, raw=raw)  # an empty answer ends the turn
        return Action(kind="invalid", raw=raw, error="no JSON object found")
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return Action(kind="invalid", raw=raw, error="the action needs a string field 'name'")
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return Action(kind="invalid", raw=raw, error="'arguments' must be a JSON object")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return Action(kind="invalid", raw=raw, error="'arguments' must be a JSON object")
    name = obj["name"].strip()
    thought = obj.get("thought") if isinstance(obj.get("thought"), str) else None
    if name == STOP:
        return Action(kind=STOP, name=STOP, thought=thought, raw=raw)
    kind = "internal" if name.startswith(INTERNAL_PREFIX) else "call"
    return Action(kind=kind, name=name, arguments=args, thought=thought, raw=raw)
