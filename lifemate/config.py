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
    kind: str = "qwen3_asr"  # qwen3_asr | phowhisper | gold (train/dev only)
    args: dict = field(default_factory=dict)
    nbest: int = 3
    bias_terms: int = 0
    history_bias: bool = False


@dataclass
class LLMSection:
    kind: str = "vllm"  # vllm | hf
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
    thought: int = 0  # >0: leading "thought" field of at most this many characters
    id_constraint: bool = False
    ask_max_params: int = 1


@dataclass
class GuardSection:
    enabled: bool = True
    check_keys: bool = True
    check_ask: bool = True
    check_repeat: bool = True
    check_ref: bool = True
    max_env_calls: int = 8


@dataclass
class AgentSection:
    max_steps: int = 16
    max_invalid: int = 2
    max_internal: int = 4
    max_rejected: int = 3
    stop_after_ask: bool = True


@dataclass
class RuntimeSection:
    seed: int = 2026
    batch_invariant: bool = False
    sample_seconds: float = 60.0  # per-sample deadline for the agent loop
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
