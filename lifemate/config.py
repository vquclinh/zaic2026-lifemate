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
    kind: str = "qwen3_asr"  # qwen3_asr | phowhisper | gipformer (round 23, second recogniser) | gold (train/dev only)
    args: dict = field(default_factory=dict)
    nbest: int = 3
    bias_terms: int = 0
    history_bias: bool = False
    bias_extended: bool = False  # also names in the assistant's replies and the profile places (asr/biasing.py)
    # Round 17: n-gram rescoring of the final request's N-best (asr/ngram.py), off when empty. {corpus: raw sentences
    # (scripts/lm_tune.py corpus_eval.txt for dev / unseen, corpus_all.txt for the test), params: its params.json}.
    # Applied after the transcript cache is read or written: the cache always keeps the recogniser's own order.
    lm: dict = field(default_factory=dict)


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
    # Round 13, retrieved examples (agent/layers.py ExamplePool), off by default: the `examples` train requests most
    # similar to the final request (text of `examples_data`, ids of `examples_ids`; only requests whose calls all use
    # installed tools) are shown with their gold calls before the final request.
    examples: int = 0
    examples_data: str | None = None  # a train split folder, e.g. /content/data/train
    examples_ids: str = "eval/splits/train_fit_seen.txt"  # never dev or unseen ids


@dataclass
class GrammarSection:
    enabled: bool = True
    thought: int = 0  # >0: optional leading "thought" field of at most this many characters; also adds THOUGHT_RULES
    # to the system prompt (round 16: adapters trained on scripts/apply_thoughts.py data need grammar.thought=240)
    id_constraint: bool = False
    ask_max_params: int = 1


@dataclass
class GuardSection:
    enabled: bool = True
    check_keys: bool = True
    check_ask: bool = True
    check_repeat: bool = True
    check_ref: bool = True
    check_grounding: bool = False  # U4c: soft check that exact-match text arguments were heard or read
    max_env_calls: int = 8
    snap: bool = False  # round 2: replace a near-miss name by the known value it is close to (guard/snapping.py)
    snap_ratio: float = 0.85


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
# Round 32: sell_held and wallet_short are OFF by default too (code kept). Both block a call and let the model pick
# again, and on public the new pick was worse in the one answer each changed: sell_held made the model sell another
# symbol after the block, wallet_short made it pay a different amount. A public patch with all round-30 answers but
# those two scored 71.82, the same patch with them 71.52 (vote5 base 71.74).
# Round 33: empty_relax is ON again. Round 31 turned it off because 14 history turns never read again without the
# filter, but the history turns follow other conventions than the final answers (cell 33C: e.g. contacts.search in the
# early batch is empty in 55 of 55 history turns and has a query in 143 of 143 final answers), so they cannot judge a
# rule. On public the r32 run (off) changed 15 answers that empty_relax had made: without the full list the model
# shortens the misheard name and searches again, gives up, or invents a value; the run lost 0.57 against the patch with
# the same rules and empty_relax on. On the 1,545 train answers: net 0 (train_0640 lower, train_1031 higher).
# Otherwise = all of agent/rules.py RULE_NAMES (tests/test_round13.py checks it): the seven of round 12 (public 67.70), the
# four of round 14 (public 68.85; dev/unseen losses were run-to-run drift with no rule in the trace) and event_end of
# round 16 (end = start + 1 h on calendar events of the "seq2" data batch) and days_hours of round 17 (a stay said in
# days, sent as hours = the number of days), wallet_branch (the follow-up of the bill branch that was paid),
# meeting_no_join and known_email (round 17, from train gold conventions), threshold_hint (the case of a numeric
# condition, decided from the results) and six of round 18: weather_pick (the decided branch of a two-branch weather
# condition), failed_relist (a listing read after a call the app turned down as not found), capacity_check (no
# booking past what a listing shows is left), already_done (no write on what a listing shows is already done) and
# checkout_empty (no checkout after a product search that found nothing), and alert_offset (a price alert "lên thêm /
# xuống N" is relative to the current price), and two asked at stop in round 19: stop_retry (a turned-down read run
# again with the value of the one listed item the request names) and order_checkout (a cart left unpaid when the
# request says to order), and pm_hour (a written hour 1-11 when every clock time of the request is "chiều" / "tối"), ask_after_done (no ask for a tool this turn already called with
# those parameters) and already_done also reads the status a write result shows; round 21: symbol_first (the
# portfolio before a made-up stock symbol), draft_no_send (no email.send when a draft was asked) and twelve_twin (no
# second create 12 hours from the first when one time was said), vehicle_ask (ask for the vehicle of a booking when
# nothing in the conversation names one); round 22 (train-only apps): robot_stop_quiet (no robot status read when the
# request only stops the robot), log_past (a timed log is not in the future), relist_once (no second listing read
# after one that listed items), door_not_camera (a door check reads the locks, not a camera), rule_check (read the
# schedule rules before "chưa có hẹn thì cài"), scene_status (read the home before asking about a device or scene) and
# camera_branch (nothing done when the camera read shows the condition does not hold), payment_unsaid (no payment
# method nobody chose), contact_known (no new search for a contact the history shows), meeting_list_ask (list the
# meetings before asking which to join), meeting_time (join the one listed meeting at the said clock time) and
# calc_clock (no calculator expression with a clock time or a date); round 24: note_list_first (list the notes before
# an append that names one), note_tie_ask / package_tie_ask (ask which note / shipment when the words naming it fit two
# or more), arm_mode_ask (ask the alarm mode when the request says none and what came before names two),
# lottery_number_ask (ask the ticket number when nobody said or showed it), all four asked after the other parts of the
# request, and unit_dimension (a unit conversion between two kinds of unit takes the unit the request names)


@dataclass
class AgentSection:
    max_steps: int = 16
    max_invalid: int = 2
    max_internal: int = 4
    max_rejected: int = 3
    stop_after_ask: bool = True
    plan_tracker: bool = False  # round 11: remind once when stopping with a planned write not called (agent/loop.py)
    # Round 12: hard-coded rule families (agent/rules.py RULE_NAMES). On by default since round 12 kept all seven
    # (above the base on dev and unseen for both candidates); agent.rules=[] switches them off.
    rules: list[str] = field(default_factory=lambda: list(DEFAULT_RULES))
    # Round 13, LLM layers (agent/layers.py), each off by default:
    # self_correct: a request with a self-correction marker ("à không", "ấy nhầm", "mà thôi") is rewritten by the LLM
    # into the final request, shown as the first hypothesis; `self_correct_role` picks the adapter (a role without
    # an adapter in llm.args.roles is the base model).
    self_correct: bool = False
    self_correct_role: str = "rewrite"
    # item_check: before a write whose ID argument was picked from a listing of 2 or more items of that kind, the LLM
    # answers a multiple-choice question about which item the request means; when it names another listed item, the
    # call uses that one.
    item_check: bool = False
    item_check_role: str = "executor"
    item_check_max: int = 12  # listings longer than this are not checked
    candidates: int = 1  # U1: actions decoded per step (greedy + seeded samples), then voted
    filter_candidates: bool = True  # drop candidates that fail a hard guard check before the vote
    tie_break: str = "greedy"  # greedy | logprob
    vote_key: str = "exact"  # round 29: "match" = free-text arguments do not split the vote (agent/select.py)
    # Round 2, adaptive voting: draw `adaptive_first` candidates, add `adaptive_step` while the vote confidence is
    # below `adaptive_confidence`, at most `candidates` in all (agent/select.py).
    adaptive: bool = False
    adaptive_first: int = 3
    adaptive_step: int = 2
    adaptive_confidence: float = 0.9


@dataclass
class VerifierSection:
    """Round 2: yes/no verifier over the leading actions of a split vote (agent/verifier.py). The verifier is the
    `verifier` role of llm.args.roles (a LoRA, Phase 3), or the base model when no adapter is set."""
    enabled: bool = False
    below: float = 0.9  # called when the vote confidence is below this
    top: int = 3


@dataclass
class PlanSection:
    """U2 + U5: one plan step before the first action (agent/plan.py)."""
    enabled: bool = False
    request_chars: int = 300
    max_calls: int = 6
    candidates: int = 1
    stop_on_none: bool = False
    # Round 6, ask threshold: ask when P(ask) at the mode of the greedy plan reaches this, even if another mode won
    # (None: arg-max as before; 0: every plan that did not ask is decoded again as "ask", the measurement run of
    # eval/ask_threshold.py). mode_probs only records P(act / ask / none) in the trace.
    ask_threshold: float | None = None
    mode_probs: bool = False
    top_logprobs: int = 20


@dataclass
class RuntimeSection:
    seed: int = 2026
    batch_invariant: bool = False
    # Per-sample deadline of the agent loop. The limit is 30 s per sample on the A30 including speech recognition,
    # and a sample over the limit scores 0, so the loop stops early and keeps what it has done.
    sample_seconds: float = 24.0
    # Speech recognition and the agent share the 30 s of a sample: the agent deadline is also capped at
    # asr_and_agent_seconds minus the recognition time of that sample (PhoWhisper takes about 2 s per turn on an A100,
    # so a 3-turn sample can spend 10 s or more in recognition on the A30).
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
    verifier: VerifierSection = field(default_factory=VerifierSection)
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
