"""System configuration (configs/*.yaml). One file describes one complete system: recogniser, language model,
prompt, grammar, guard, agent limits and time budget. Dotted overrides (`llm.args.model=/models/x`) let notebooks and
the Docker entrypoint change a field without editing the file."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ASRSection:
    kind: str = "phowhisper"  # phowhisper | gold (the reference text, train and dev only)
    args: dict = field(default_factory=dict)
    nbest: int = 3
    bias_terms: int = 0  # names from the history and the profile given to Whisper as a prompt (asr/biasing.py)
    history_bias: bool = False  # the bias prompt on the history turns too


@dataclass
class LLMSection:
    kind: str = "vllm"  # vllm | oracle (replays the gold calls, train and dev only)
    args: dict = field(default_factory=dict)


@dataclass
class PromptSection:
    nbest: int = 3
    internal_tools: bool = True
    tool_role: str = "tool"
    max_prompt_tokens: int = 12000


@dataclass
class GrammarSection:
    enabled: bool = True
    ask_max_params: int = 1


@dataclass
class GuardSection:
    enabled: bool = True
    check_keys: bool = True
    check_ask: bool = True
    check_repeat: bool = True
    check_ref: bool = True
    max_env_calls: int = 8


# The hard-coded rule families of agent/rules.py and agent/rules30.py (all of RULE_NAMES; tests/test_round13.py
# checks it). Each was kept only when it was not negative on any measured set (dev, unseen, the train answers, public)
# and positive pooled; agent/rules.py gives the evidence of every family.
DEFAULT_RULES = ("produce", "no_reread", "weather_branch", "superlative_tie", "span_minutes", "day_of_month",
                 "unique_match", "origin_location", "no_repeat", "empty_relax", "weather_more", "event_end",
                 "days_hours", "wallet_branch", "meeting_no_join",
                 "known_email", "threshold_hint", "weather_pick", "failed_relist", "capacity_check",
                 "already_done", "checkout_empty", "alert_offset", "stop_retry", "order_checkout",
                 "pm_hour", "ask_after_done",
                 "threshold_stop", "symbol_first", "draft_no_send", "twelve_twin",
                 "vehicle_ask", "robot_stop_quiet", "log_past", "relist_once", "door_not_camera",
                 "rule_check", "scene_status", "camera_branch", "payment_unsaid", "contact_known",
                 "meeting_list_ask", "meeting_time", "calc_clock", "note_list_first", "note_tie_ask",
                 "arm_mode_ask", "lottery_number_ask", "unit_dimension",
                 "package_tie_ask", "meeting_start_ask", "goal_steps_ask", "reward_tie_ask",
                 "transfer_source", "day_filter", "route_number", "id_kind", "cart_only",
                 "servings_unsaid", "near_seq", "meeting_contacts", "bus_not_train",
                 "flight_code")


@dataclass
class AgentSection:
    max_steps: int = 16
    max_invalid: int = 2
    max_internal: int = 4
    max_rejected: int = 3
    stop_after_ask: bool = True
    rules: list[str] = field(default_factory=lambda: list(DEFAULT_RULES))  # agent.rules=[] switches them off
    candidates: int = 1  # actions decoded per step (greedy + seeded samples), then voted (agent/select.py)
    filter_candidates: bool = True  # drop candidates that fail a hard guard check before the vote


@dataclass
class PlanSection:
    """One plan step before the first action (agent/plan.py)."""
    enabled: bool = False
    request_chars: int = 300
    max_calls: int = 6


@dataclass
class RuntimeSection:
    seed: int = 2026
    # Per-sample deadline of the agent loop. The limit is 30 s per sample on the A30 including speech recognition,
    # and a sample over the limit scores 0, so the loop stops early and keeps what it has done.
    sample_seconds: float = 24.0
    # Speech recognition and the agent share the 30 s of a sample: the agent deadline is also capped at
    # asr_and_agent_seconds minus the recognition time of that sample.
    asr_and_agent_seconds: float | None = 28.0
    total_seconds: float | None = None  # whole-run budget; later samples get an empty answer if it runs out
    log_dir: str | None = "result/logs"


@dataclass
class SystemConfig:
    name: str = "system"
    asr: ASRSection = field(default_factory=ASRSection)
    llm: LLMSection = field(default_factory=LLMSection)
    prompt: PromptSection = field(default_factory=PromptSection)
    grammar: GrammarSection = field(default_factory=GrammarSection)
    guard: GuardSection = field(default_factory=GuardSection)
    agent: AgentSection = field(default_factory=AgentSection)
    plan: PlanSection = field(default_factory=PlanSection)
    runtime: RuntimeSection = field(default_factory=RuntimeSection)


def _parse_value(text: str):
    return yaml.safe_load(text)


def apply_overrides(raw: dict, overrides: list[str] | None) -> dict:
    raw = copy.deepcopy(raw)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = raw
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return raw


def _build(cls, data: dict):
    names = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        default = names[key].default_factory() if callable(names[key].default_factory) else None
        if default is not None and hasattr(default, "__dataclass_fields__") and isinstance(value, dict):
            kwargs[key] = _build(type(default), value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> SystemConfig:
    raw = {}
    if path:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    return _build(SystemConfig, apply_overrides(raw, overrides))
