"""Round 16: short reasoning ("thought") and exact helpers on the decision steps of SFT trajectories.

The adapters so far map the request straight to JSON actions: no step ever holds reasoning, and local.calc /
local.time are never used because no gold replay contains them (0 of 374 dev + unseen answers call a helper). Most
points lost with reference transcripts are conditions, arithmetic on times and amounts, choosing among listed items
and asking when several match. This module adds what the model should learn to write before such a step:

- decision steps of a trajectory (`decision_steps`): every write call, every sys.ask_missing_info, and a stop that
  comes after reads only (a request whose condition turned out false, or nothing to do); plain reads get nothing;
- a teacher prompt per decision step (`teacher_messages`): the tools used, the context, the request, the steps so far
  with their results, and the correct next action; a large model writes the thought that leads to that action
  (rationalization, STaR: Zelikman et al., NeurIPS 2022; distilled rationales: Hsieh et al., Findings of ACL 2023;
  thought before action: ReAct, ICLR 2023) and, when a value of the action is computed, the local.time /
  local.calc call that computes it;
- a helper is kept only when running it gives a value of the gold action (`verify_helper`): the calculator is used
  only where it provably produces the answer (Toolformer, NeurIPS 2023; PAL, ICML 2023);
- `inject` writes the thoughts and helpers into the trajectory exactly as the agent would have rendered them
  (prompt/builder.py action_text, Conversation tool messages) and adds THOUGHT_RULES to the system message, so a
  trajectory is byte for byte what inference with grammar.thought > 0 shows the model.
"""
from __future__ import annotations

import hashlib
import json
import re

from ..agent.actions import STOP, parse_action
from ..agent.internal_tools import INTERNAL_TOOLS, run_internal
from ..io.catalog import ASK_TOOL
from ..prompt.builder import THOUGHT_RULES, action_text
from ..prompt.history import dumps
from .trajectories import targets

THOUGHT_CHARS = 240
_TOOL_HEAD = re.compile(r"^(?P<name>[\w-]+\.[\w-]+) \[(?P<kind>read|write|meta)\]", re.M)
_NOW = re.compile(r"full ISO: (\S+)")
_READ_VERBS = ("get", "list", "search", "find", "check", "read", "track", "status", "history", "my_", "quote", "next")

TEACHER_RULES = """You write the short private reasoning ("thought") that a phone assistant writes right before one of its actions. The assistant completes spoken Vietnamese requests by calling app tools.

You get: the assistant's rules, every installed app with its tools, the full schema of the tools that matter here, the context, the user's request (speech recognition hypotheses; the "clean request" is what the user really said), the steps done so far with their results, and the CORRECT next action.

Write the thought that leads to exactly that action:
- name the deciding facts from the request, the history and the results: a condition and the value that decides it, how many listed items match and which one, the number or time that was computed, or what is missing or ambiguous;
- for a stop: the reason nothing (more) is done, e.g. the condition is false (give the value), the user withdrew the request, no installed app can do it (name what is missing), it is small talk, or it was already done in the history;
- for sys.ask_missing_info: which value cannot be determined and why (missing from the request, or which several items match);
- the thought must agree with the action: never say a request can be done before a stop, never pick an item before an ask;
- do not restate the action or its arguments, and never write filler such as "all required parameters are provided";
- at most 200 characters, in English only (Vietnamese only for names, titles and quoted words, kept exactly as written); no double quotes (put single quotes around a title if needed);
- never mention that the action was given to you, never use words like "correct", "gold", "expected".

If a value in the action had to be computed (a time shifted by minutes, hours or days, minutes between two times, a total, a difference, a product), also give ONE helper call that computes it exactly:
- local.time: {"base": "<ISO datetime from the context or the results, or \\"now\\">", "add_minutes": int, "add_hours": int, "add_days": int, "set_time": "HH:MM"} (base required, the rest optional); it returns datetime, date and time;
- local.calc: {"expression": "<arithmetic with + - * / // % min max abs round and comparisons>"}; it returns value.
Otherwise helper is null. Values copied from the request or a result are not computed.

Answer with JSON only: {"thought": "...", "helper": null} or {"thought": "...", "helper": {"name": "local.time", "arguments": {...}}}."""

TEACHER_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string", "minLength": 1, "maxLength": 400},
        "helper": {"anyOf": [
            {"type": "null"},
            {"type": "object",
             "properties": {"name": {"enum": list(INTERNAL_TOOLS)}, "arguments": {"type": "object"}},
             "required": ["name", "arguments"], "additionalProperties": False}]},
    },
    "required": ["thought", "helper"],
    "additionalProperties": False,
}


# =====================================================================================================================
# reading a trajectory
# =====================================================================================================================
def tool_kinds(system_text: str) -> dict[str, str]:
    """app.tool -> read / write / meta, from the tool headers of the system message (prompt/schema_compact.py)."""
    return {m.group("name"): m.group("kind") for m in _TOOL_HEAD.finditer(system_text)}


def kind_of(name: str, kinds: dict[str, str]) -> str:
    if name in kinds:
        return kinds[name]
    if name == ASK_TOOL:
        return "meta"
    if name in INTERNAL_TOOLS:
        return "internal"
    tool = name.split(".", 1)[-1]
    return "read" if tool.startswith(_READ_VERBS) else "write"


def first_action(row: dict) -> int:
    """Index of the first executor action (after the plan message when the trajectory has one)."""
    messages = row["messages"]
    first = next(i for i, m in enumerate(messages) if m.get("role") == "assistant")
    return first + 1 if row.get("plan") else first


def actions(row: dict) -> list[tuple[int, object]]:
    """(message index, parsed action) of every executor action, in order."""
    out = []
    for i in range(first_action(row), len(row["messages"])):
        m = row["messages"][i]
        if m.get("role") == "assistant":
            out.append((i, parse_action(m.get("content") or "")))
    return out


def decision_steps(row: dict) -> list[int]:
    """Message indices of the actions that get a thought: writes, asks, helpers, and a stop after reads only."""
    kinds = tool_kinds(row["messages"][0].get("content") or "")
    steps, wrote = [], False
    for i, a in actions(row):
        if a.kind == "invalid":
            continue
        if a.kind == STOP:
            if not wrote:
                steps.append(i)
            continue
        k = kind_of(a.name, kinds)
        if a.name == ASK_TOOL or k in ("write", "internal"):
            steps.append(i)
            wrote = wrote or k == "write"
    return steps


def now_of(row: dict) -> str | None:
    m = _NOW.search(row["messages"][0].get("content") or "")
    return m.group(1) if m else None


# =====================================================================================================================
# teacher prompt
# =====================================================================================================================
def _section(text: str, title: str) -> str:
    """One "# Title" section of the system message, without its heading."""
    m = re.search(rf"^# {re.escape(title)}\n(.*?)(?=^# |\Z)", text, re.S | re.M)
    return m.group(1).strip() if m else ""


def tool_blocks(system_text: str, names: set[str]) -> str:
    """The rendered blocks (header + parameter lines) of the named tools."""
    tools = _section(system_text, "Tools")
    out, keep = [], False
    for line in tools.splitlines():
        head = _TOOL_HEAD.match(line)
        if head:
            keep = head.group("name") in names
        elif line and not line.startswith(" "):
            keep = False  # an app line or a short app description
        if keep:
            out.append(line)
    return "\n".join(out)


def installed_overview(system_text: str) -> str:
    """Every installed app (its heading line) with the names and kinds of its tools, without parameters: the teacher
    needs it to explain a stop or an ask caused by an app or tool that is not installed."""
    out, tools = [], []
    for line in _section(system_text, "Tools").splitlines():
        if line.startswith("## "):
            if tools:
                out.append("  tools: " + ", ".join(tools))
            out.append(line[3:])
            tools = []
        else:
            head = _TOOL_HEAD.match(line)
            if head:
                tools.append(f"{head.group('name')} [{head.group('kind')}]")
    if tools:
        out.append("  tools: " + ", ".join(tools))
    return "\n".join(out)


def agent_rules(system_text: str) -> str:
    """The "Rules:" block of the system message (the conventions the actions follow)."""
    m = re.search(r"^Rules:\n(.*?)(?=\n\n)", system_text, re.S | re.M)
    return m.group(1).strip() if m else ""


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " …"


def teacher_messages(row: dict, index: int, result_chars: int = 1500) -> list[dict]:
    """Chat messages for the teacher about the action at message `index` of the trajectory."""
    messages = row["messages"]
    system = messages[0].get("content") or ""
    acts = actions(row)
    names = {a.name for i, a in acts if i <= index and a.kind not in ("invalid", STOP)}
    target = parse_action(messages[index].get("content") or "")
    if target.name == ASK_TOOL:
        names.add(str((target.arguments or {}).get("tool_name")))
    names.add(ASK_TOOL)
    plan = {}
    if row.get("plan"):
        try:
            plan = json.loads(messages[first_action(row) - 1].get("content") or "{}")
        except json.JSONDecodeError:
            plan = {}
    steps = []
    for m in messages[first_action(row):index]:
        role = "Action" if m.get("role") == "assistant" else "Result"
        steps.append(f"{role}: {_short(m.get('content') or '', result_chars)}")
    parts = [
        "# Assistant rules\n" + agent_rules(system),
        "# Installed apps\n" + installed_overview(system),
        "# Tools used here\n" + tool_blocks(system, names),
        "# Context\n" + _section(system, "Context"),
        "# Calendar\n" + _section(system, "Calendar"),
        messages[1].get("content") or "",
        "# Clean request\n" + str(plan.get("request") or "(not given)"),
        "# Steps so far\n" + ("\n".join(steps) if steps else "(none: this is the first action)"),
        "# Correct next action\n" + (messages[index].get("content") or ""),
    ]
    return [{"role": "system", "content": TEACHER_RULES}, {"role": "user", "content": "\n\n".join(parts)}]


def job_key(teacher: list[dict]) -> str:
    return hashlib.sha1(json.dumps(teacher, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def parse_teacher(text: str) -> dict | None:
    """{"thought", "helper"} from the teacher's answer, or None."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    thought = obj.get("thought")
    if not isinstance(thought, str) or not thought.strip():
        return None
    thought = drop_filler(thought)
    if not thought or not english_enough(thought):
        return None
    helper = obj.get("helper")
    if not (isinstance(helper, dict) and helper.get("name") in INTERNAL_TOOLS and isinstance(helper.get("arguments"), dict)):
        helper = None
    return {"thought": clean_thought(thought), "helper": helper}


_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


_FILLER = re.compile(r"\b(all (the )?required|required (parameters?|values?|info\w*|fields?)\b.*\b(are|is|was|were) "
                     r"(present|provided|available|given|known|inferred|specified|clear))", re.I)
_SENTENCE = re.compile(r"(?<=[.;!])\s+")
_QUOTED = re.compile(r"'[^']*'")


def drop_filler(text: str) -> str:
    """The thought without sentences that only say the arguments are complete (they carry no decision)."""
    kept = [x for x in _SENTENCE.split(" ".join(text.split())) if x and not _FILLER.search(x)]
    return " ".join(kept).strip(" ,;")


def english_enough(text: str) -> bool:
    """False when most words outside single quotes are Vietnamese (the student's thoughts are kept in one language)."""
    words = re.findall(r"[^\W\d_]+", _QUOTED.sub(" ", text))
    if len(words) < 4:
        return True
    vietnamese = sum(1 for w in words if any(ord(ch) > 127 for ch in w))
    return vietnamese / len(words) <= 0.4


def clean_thought(text: str, limit: int = THOUGHT_CHARS) -> str:
    """One line of at most `limit` characters that the action grammar can produce: XGrammar turns a string with a
    maxLength into raw characters only ([^"\\\\\\r\\n]{1,n}, no escapes), so a double quote, a backslash or a control
    character in a training thought would be a target the model can never decode."""
    text = _CONTROL.sub(" ", text).replace('"', "'").replace("\\", "/")
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    stop = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[:stop + 1] if stop > limit // 2 else cut.rstrip(" ,;")).strip()


# =====================================================================================================================
# helpers and injection
# =====================================================================================================================
def _gold_values(arguments: dict) -> list:
    out = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif not isinstance(v, bool):
            out.append(v)
    walk(arguments or {})
    return out


def helper_arguments(name: str, arguments: dict) -> dict | None:
    """The helper's arguments as the action grammar writes them: its parameters in schema order (llm/grammar.py
    INTERNAL_SCHEMAS), integers as integers, local.time's base defaulting to "now"; None when they cannot be."""
    from ..llm.grammar import INTERNAL_SCHEMAS, TIME
    if name not in INTERNAL_SCHEMAS:
        return None
    props, required = INTERNAL_SCHEMAS[name]
    given = {k: v for k, v in arguments.items() if v not in (None, "")}
    if name == "local.time":
        given.setdefault("base", "now")
    out = {}
    for key, spec in props.items():
        if key not in given:
            continue
        v = given[key]
        if spec.get("type") == "integer":
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                return None
            try:
                f = float(v)
            except ValueError:
                return None
            if f != int(f):
                return None
            v = int(f)
            if v == 0:
                continue
        elif not isinstance(v, str):
            return None
        if key == "set_time" and not re.match(TIME, v):
            return None
        out[key] = v
    if set(given) - set(props) or not set(required) <= set(out):
        return None
    return out


def verify_helper(helper: dict | None, action_arguments: dict, now: str | None) -> dict | None:
    """The helper's result when running it gives one of the action's values, else None."""
    if not helper or not now:
        return None
    args = helper_arguments(helper["name"], helper.get("arguments") or {})
    if args is None:
        return None
    result = run_internal(helper["name"], args, now)
    if not result.get("ok"):
        return None
    values = _gold_values(action_arguments)
    if helper["name"] == "local.time":
        found = {result.get("datetime"), result.get("time"), result.get("date")}
        hit = any(isinstance(v, str) and v in found for v in values)
    else:
        value = result.get("value")
        hit = isinstance(value, (int, float)) and not isinstance(value, bool) and any(
            isinstance(v, (int, float)) and abs(v - value) < 1e-9 for v in values)
    return {"arguments": args, "result": result} if hit else None


def with_thought_rules(system_text: str) -> str:
    if THOUGHT_RULES in system_text:
        return system_text
    return system_text.replace("\n\n# Tools\n", "\n\n" + THOUGHT_RULES + "\n\n# Tools\n", 1)


def _with_thought(content: str, thought: str) -> str:
    obj = json.loads(content)
    obj.pop("thought", None)
    return action_text(obj["name"], obj.get("arguments") or {}, thought)


def inject(row: dict, notes: dict[int, dict]) -> dict:
    """A copy of the trajectory with the thoughts (and verified helpers) of `notes` = {message index: {"thought",
    "helper": None | {"name", "arguments", "result"}}} written in, the thought rules in the system message, and the
    targets recomputed."""
    messages = [dict(m) for m in row["messages"]]
    tool_role = next((m["role"] for m in messages[2:] if m.get("role") in ("tool", "user")), "tool")
    messages[0]["content"] = with_thought_rules(messages[0].get("content") or "")
    helpers = 0
    for index in sorted(notes, reverse=True):
        note = notes[index]
        thought = clean_thought(note["thought"])
        helper = note.get("helper")
        if helper:
            call = action_text(helper["name"], helper["arguments"], thought)
            content = dumps(helper["result"])
            result = {"role": "tool", "content": content} if tool_role == "tool" else \
                {"role": "user", "content": "Result: " + content}
            messages[index:index] = [{"role": "assistant", "content": call}, result]
            helpers += 1
        else:
            messages[index]["content"] = _with_thought(messages[index]["content"], thought)
    out = dict(row)
    out["messages"] = messages
    out["targets"] = targets(messages)
    out["thoughts"] = len(notes)
    out["helpers"] = helpers
    return out
