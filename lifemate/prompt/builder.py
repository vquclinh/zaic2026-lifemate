"""Prompt builder shared by inference and training, so the model always sees the same rendering.

Message layout (stable parts first, so the serving engine's prefix cache is reused across steps):

    system     rules, tools of the installed apps, context, calendar table
    user       conversation history and the final request (ASR N-best)
    assistant  action of step 1 (JSON)
    tool       result of step 1 (or guard feedback, or an internal-tool result)
    ...
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..io.catalog import Catalog
from .calendar import calendar_rows, render_now
from .history import dumps, render_history
from .schema_compact import render_tools

RULES = """You are LifeMate, a phone assistant that completes the user's spoken Vietnamese request by calling the tools of the apps installed on the phone. Every tool call is executed for real and recorded, so call only what the request needs.

Output exactly one action per step, as JSON:
- a tool call: {"name": "<app.tool>", "arguments": {...}}
- an internal helper (local.calc, local.time): same form; it is run privately and is not recorded
- stop: {"name": "stop", "arguments": {}}

Rules:
- Handle only the final request. The history gives context; its calls are already done. Ignore small talk.
- Read before you write when you need an ID or a value you do not know yet. Do not re-read what the history or earlier steps already show.
- IDs (x-ref arguments) must come from an earlier tool result in the history or in this turn. Never invent them.
- Datetimes: full ISO-8601 with seconds and the user's offset, e.g. 2026-11-16T17:00:00+07:00. Dates: YYYY-MM-DD. Money: an integer number of đồng, e.g. 845000. Use the calendar table for relative days and local.time / local.calc for arithmetic.
- Free-text arguments (messages, titles, notes, places) stay short and close to the user's words.
- Fill optional arguments only when the user gives the value.
- If a required value cannot be determined (missing, or several matches), do what can be done, then call sys.ask_missing_info with the tool and the missing parameter, and stop. It is always the last call.
- If no installed app can do the request, or the user withdraws it, stop without calling any tool.
- When the request is fully handled, stop."""


PLAN_RULES = """Before the first action, write a plan as JSON:
{"request": "<the final request as one clean Vietnamese sentence>", "mode": "act" | "ask" | "none", "calls": ["<app.tool>", ...]}
- request: fix speech recognition errors using all hypotheses and the history; keep names, numbers and quoted words exactly as the user said them.
- mode: "act" when the request can be done, "ask" when a required value is missing or ambiguous, "none" when no installed app can do it or nothing is asked.
- calls: the tools you intend to call, in order; empty when mode is "none".
Then output the actions one by one."""


THOUGHT_RULES = """Thought: before a write call, sys.ask_missing_info, local.calc / local.time, or a stop that follows reads, put a short "thought" field first: the facts from the request and the results that decide the action (a condition and its value, how many items match, the computed time or amount), e.g. {"thought": "...", "name": "<app.tool>", "arguments": {...}}. Plain reads need no thought."""


@dataclass
class PromptConfig:
    nbest: int = 3
    internal_tools: bool = True
    thought: bool = False  # round 16: explain the "thought" field (THOUGHT_RULES); pair with grammar.thought > 0
    plan: bool = False  # explain the plan step (agent/plan.py) in the rules
    rules: str = RULES
    tool_role: str = "tool"  # "tool" or "user", depending on the model's chat template


@dataclass
class TrimState:
    short_apps: set[str] = field(default_factory=set)
    shrink_before: int = 0
    drop_text_before: int = 0
    nbest: int | None = None


class Conversation:
    """The messages of one sample: a fixed head plus the steps of the current turn."""

    def __init__(self, head: list[dict], tool_role: str):
        self.head = head
        self.steps: list[dict] = []
        self.tool_role = tool_role

    def messages(self) -> list[dict]:
        return self.head + self.steps

    def _tool_message(self, payload) -> dict:
        content = dumps(payload)
        if self.tool_role == "tool":
            return {"role": "tool", "content": content}
        return {"role": "user", "content": "Result: " + content}

    def add_action(self, action_text: str) -> None:
        self.steps.append({"role": "assistant", "content": action_text})

    def replace_last_action(self, action_text: str) -> None:
        """Show another action in place of the last one (a rule changed the call before it was made)."""
        if self.steps and self.steps[-1]["role"] == "assistant":
            self.steps[-1] = {"role": "assistant", "content": action_text}
        else:
            self.add_action(action_text)

    def add_result(self, result) -> None:
        self.steps.append(self._tool_message(result))

    def add_feedback(self, error: str) -> None:
        self.steps.append(self._tool_message({"ok": False, "not_executed": True, "error": error}))


class PromptBuilder:
    def __init__(self, catalog: Catalog, config: PromptConfig | None = None):
        self.catalog = catalog
        self.config = config or PromptConfig()

    # -- rendering -----------------------------------------------------------------------------
    def system_text(self, sample: dict, trim: TrimState) -> str:
        ctx = sample["context"]
        profile = ctx.get("user_profile") or {}
        loc = ctx.get("location") or {}
        prof_lines = [f"{k}: {v}" for k, v in profile.items() if v not in (None, "")]
        tools = render_tools(self.catalog, ctx.get("installed_apps") or {}, trim.short_apps, self.config.internal_tools)
        parts = [
            self.config.rules + ("\n\n" + PLAN_RULES if self.config.plan else "")
            + ("\n\n" + THOUGHT_RULES if self.config.thought else ""),
            "# Tools\n" + tools,
            "# Context\n"
            + f"Now: {render_now(ctx['current_time'], ctx.get('timezone'))}\n"
            + (f"Location: lat {loc.get('lat')}, lng {loc.get('lng')}\n" if loc else "")
            + "User profile: " + ("; ".join(prof_lines) if prof_lines else "(none)"),
            "# Calendar\n" + "\n".join(calendar_rows(ctx["current_time"])),
        ]
        return "\n\n".join(parts)

    def user_text(self, sample: dict, history_transcripts: dict[int, str], final_nbest: list[str],
                  trim: TrimState, examples: str = "") -> str:
        nbest = final_nbest[: (trim.nbest or self.config.nbest)] or [""]
        history = render_history(sample.get("history") or [], history_transcripts, trim.drop_text_before,
                                 trim.shrink_before)
        if len(nbest) == 1:
            request = nbest[0]
        else:
            request = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(nbest))
            request = "(speech recognition hypotheses, most likely first)\n" + request
        shown = f"{examples}\n\n" if examples else ""  # round 13: retrieved examples (agent/layers.py)
        return f"# History (oldest first)\n{history}\n\n{shown}# Final request\n{request}"

    def build(self, sample: dict, history_transcripts: dict[int, str], final_nbest: list[str],
              trim: TrimState | None = None, examples: str = "") -> Conversation:
        trim = trim or TrimState()
        head = [
            {"role": "system", "content": self.system_text(sample, trim)},
            {"role": "user", "content": self.user_text(sample, history_transcripts, final_nbest, trim, examples)},
        ]
        return Conversation(head, self.config.tool_role)

    # -- token budget ---------------------------------------------------------------------------
    def build_within_budget(self, sample: dict, history_transcripts: dict[int, str], final_nbest: list[str],
                            count_tokens, max_prompt_tokens: int, examples: str = "") \
            -> tuple[Conversation, TrimState]:
        """Build the prompt and apply the trimming steps in order until it fits:
        1. short descriptions for apps not mentioned in the request or the history,
        2. shortened results in the older half of the history,
        3. no assistant text in the older half of the history,
        4. 1-best only for the final request,
        5. shortened results and no assistant text in the whole history,
        6. no retrieved examples (round 13)."""
        trim = TrimState()
        conv = self.build(sample, history_transcripts, final_nbest, trim, examples)
        if count_tokens(conv.messages()) <= max_prompt_tokens:
            return conv, trim
        mentioned = self._mentioned_apps(sample, history_transcripts, final_nbest)
        installed = self.catalog.installed_app_ids(sample["context"].get("installed_apps") or {})
        n_hist = len(sample.get("history") or [])
        steps = [
            lambda t: setattr(t, "short_apps", {a for a in installed if a not in mentioned}),
            lambda t: setattr(t, "shrink_before", n_hist // 2),
            lambda t: setattr(t, "drop_text_before", n_hist // 2),
            lambda t: setattr(t, "nbest", 1),
            lambda t: (setattr(t, "shrink_before", n_hist), setattr(t, "drop_text_before", n_hist)),
        ]
        for step in steps:
            step(trim)
            conv = self.build(sample, history_transcripts, final_nbest, trim, examples)
            if count_tokens(conv.messages()) <= max_prompt_tokens:
                return conv, trim
        if examples:
            conv = self.build(sample, history_transcripts, final_nbest, trim)
        return conv, trim

    def _mentioned_apps(self, sample, history_transcripts, final_nbest) -> set[str]:
        apps = set()
        for turn in sample.get("history") or []:
            for call in turn.get("tool_calls") or []:
                apps.add(call.get("name", "").split(".", 1)[0])
        text = " ".join(list(history_transcripts.values()) + list(final_nbest)).lower()
        for app in self.catalog.apps:
            for word in (app.get("name_vi") or "").lower().split():
                if len(word) > 3 and word in text:
                    apps.add(app["id"])
        return apps


def action_text(name: str, arguments: dict, thought: str | None = None) -> str:
    """Canonical JSON text of an action, as the model must produce it (used for SFT targets as well)."""
    obj = {"thought": thought} if thought else {}
    obj.update({"name": name, "arguments": arguments})
    return json.dumps(obj, ensure_ascii=False)
