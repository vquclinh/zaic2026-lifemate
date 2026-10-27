"""Plan step before the first action (upgrades U2 and U5 of the architecture review).

One constrained JSON output, decoded once per sample before the executor loop:

    {"request": "<the final request, rewritten>", "mode": "act" | "ask" | "none", "calls": ["app.tool", ...]}

- request: the final request as one clean sentence, with recognition errors fixed from the N-best list and the
  history (generative error correction over N-best hypotheses: HyPoradise, NeurIPS 2023; RobustGER, ICLR 2024);
- mode: act on the request, ask for a missing value, or do nothing (no installed app can do it, or small talk);
- calls: the tools the model intends to call, in order (Pre-Act, arXiv 2505.09970; the planner role of alpha-UMi,
  EMNLP 2024).

The system prompt explains the plan format (PLAN_RULES in prompt/builder.py, switched on by prompt.plan). The plan
is added to the conversation as the first assistant message; the executor then decodes actions as before.
Both papers report the gain mainly after fine-tuning, so zero-shot the plan is only context; `stop_on_none` lets a
"none" plan end the sample without any call, and is an ablation switch.
"""
from __future__ import annotations

import json

from ..io.catalog import Catalog
from ..llm.base import Candidate
from .actions import _first_json_object
from .select import SelectConfig, select

MODES = ("act", "ask", "none")


def plan_schema(catalog: Catalog, installed_apps: dict, request_chars: int = 300, max_calls: int = 6) -> dict:
    tools = catalog.installed_tools(installed_apps)  # includes sys.ask_missing_info
    return {"type": "object",
            "properties": {"request": {"type": "string", "maxLength": request_chars},
                           "mode": {"enum": list(MODES)},
                           "calls": {"type": "array", "items": {"enum": tools}, "maxItems": max_calls}},
            "required": ["request", "mode", "calls"], "additionalProperties": False}


def plan_text(request: str, mode: str, calls: list[str]) -> str:
    """Canonical text of a plan (decoded text and training targets agree, see llm/grammar.py on separators)."""
    return json.dumps({"request": request, "mode": mode, "calls": list(calls)}, ensure_ascii=False)


def parse_plan(text: str) -> dict | None:
    obj = _first_json_object(text or "")
    if not isinstance(obj, dict) or obj.get("mode") not in MODES:
        return None
    calls = obj.get("calls") if isinstance(obj.get("calls"), list) else []
    return {"request": obj.get("request") if isinstance(obj.get("request"), str) else "", "mode": obj["mode"],
            "calls": [c for c in calls if isinstance(c, str)]}


def _plan_key(text: str) -> str | None:
    plan = parse_plan(text)
    return None if plan is None else json.dumps([plan["mode"], plan["calls"]])


def choose_plan(candidates: list[Candidate], tie_break: str = "greedy") -> tuple[dict | None, str, dict]:
    """Majority over (mode, calls); the request text of the first candidate with that key is kept."""
    chosen, info = select(candidates, None, SelectConfig(filter_guard=False, tie_break=tie_break), key=_plan_key)
    return parse_plan(chosen.text), chosen.text, info
