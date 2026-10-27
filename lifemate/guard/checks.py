"""Guard layer: checks a proposed call before it reaches env.call.

Every call that reaches env.call is recorded in the submission, rejected or not, and an unmatched call lowers
precision. A schema-rejected call never changes the state, so it can only cost points. The guard therefore stops a
call when it is certainly or very likely wrong and sends the reason back to the model instead.

Checks, in order:
  1. tool    the tool exists and belongs to an installed app (stop and internal helpers never get here)
  2. keys    every argument key is a parameter of the tool (zaic_tools accepts unknown keys, the scorer does not)
  3. ask     sys.ask_missing_info names an installed tool and parameters of that tool
  4. schema  env.validate(): required, type, enum, range, format, x-one-of; nothing is executed or recorded
  5. repeat  the same call was already executed in this turn
  6. ref     an x-ref argument holds an ID never seen in the history or in this turn's results
  7. ground  an exact-match text argument has words found nowhere in the request, history or results (off by
             default; guard/grounding.py)
  8. budget  too many calls in this turn

Checks 5 to 7 are "soft": the model sees the reason, and if it sends exactly the same call again right away, the
call is let through (the model may know better, e.g. an ID the user dictated). The other checks are "hard".
The calibration script (eval/calibrate_guards.py) replays every gold call through these checks; a hard check must
never block a gold call.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..agent.actions import canonical_call
from ..io.catalog import ASK_TOOL, Catalog
from ..prompt.id_index import IdIndex
from .grounding import Grounding, grounded_params
from .snapping import Snapper

EMPTY = (None, "", [], {})


@dataclass
class Verdict:
    ok: bool
    check: str = ""
    error: str = ""
    soft: bool = False


@dataclass
class GuardConfig:
    enabled: bool = True
    check_keys: bool = True
    check_ask: bool = True
    check_repeat: bool = True
    check_ref: bool = True
    check_grounding: bool = False
    max_env_calls: int = 8
    ask_max_params: int = 1  # every gold ask in train names exactly one parameter (217 of 217)


@dataclass
class Guard:
    catalog: Catalog
    installed_apps: dict
    validate: callable  # env.validate
    ids: IdIndex
    config: GuardConfig = field(default_factory=GuardConfig)
    executed: list[str] = field(default_factory=list)  # canonical text of calls executed in this turn
    last_rejected: str | None = None
    grounding: Grounding | None = None  # needed by the ground check only
    snapper: Snapper | None = None  # name snapping of chosen calls (agent loop), fed with every result
    allowed: set[str] = field(init=False)

    def __post_init__(self):
        self.allowed = set(self.catalog.installed_tools(self.installed_apps))

    # -- public ---------------------------------------------------------------------------------
    def check(self, call: dict) -> Verdict:
        if not self.config.enabled:
            return Verdict(True)
        key = canonical_call(call)
        insisted = key == self.last_rejected
        verdict = self._check(call, key, insisted)
        self.last_rejected = None if verdict.ok else key
        return verdict

    def peek(self, call: dict) -> Verdict:
        """The verdict check() would give, without changing the guard (used to filter candidate actions)."""
        if not self.config.enabled:
            return Verdict(True)
        key = canonical_call(call)
        return self._check(call, key, key == self.last_rejected)

    def record(self, call: dict, result) -> None:
        """Register an executed call and its result (new IDs and words become usable)."""
        self.executed.append(canonical_call(call))
        self.ids.add_call(call, result)
        if self.grounding is not None:
            self.grounding.add(result)
        if self.snapper is not None:
            self.snapper.add(call.get("arguments") or {})
            self.snapper.add(result)

    # -- checks ---------------------------------------------------------------------------------
    def _check(self, call: dict, key: str, insisted: bool) -> Verdict:
        name, args = call.get("name", ""), call.get("arguments") or {}
        if name not in self.allowed:
            known = name in self.catalog.tools
            why = "its app is not installed on this phone" if known else "no such tool"
            return Verdict(False, "tool", f"'{name}' cannot be called: {why}.")
        if len(self.executed) >= self.config.max_env_calls:
            return Verdict(False, "budget", "call budget for this request is used up; stop now.")
        if self.config.check_keys and name != ASK_TOOL:
            unknown = sorted(set(args) - set(self.catalog.param_names(name)))
            if unknown:
                return Verdict(False, "keys", f"unknown parameter(s) for {name}: {', '.join(unknown)}.")
        if self.config.check_ask and name == ASK_TOOL:
            verdict = self._check_ask(args)
            if not verdict.ok:
                return verdict
        result = self.validate(name, args)
        if not result.get("ok", False):
            return Verdict(False, "schema", f"schema error: {result.get('error')}")
        if insisted:
            return Verdict(True)
        if self.config.check_repeat and key in self.executed:
            return Verdict(False, "repeat", "this exact call was already executed in this turn; its result is above. "
                                            "Send it again only if it really must run twice.", soft=True)
        if self.config.check_ref:
            for param, collection in self.catalog.ref_params(name).items():
                value = args.get(param)
                if value in EMPTY or self.ids.observed(value):
                    continue
                known = self.ids.ids_for(collection)
                hint = f" Known {collection} IDs: {', '.join(known[:12])}." if known else \
                    f" Read {collection.split('.', 1)[0]} first to get the ID."
                return Verdict(False, "ref", f"{param}={value!r} was never returned by a tool.{hint}", soft=True)
        if self.config.check_grounding and self.grounding is not None and name != ASK_TOOL:
            for param in grounded_params(self.catalog, name):
                missing = self.grounding.missing(args.get(param))
                if missing:
                    return Verdict(False, "ground", f"{param}={args[param]!r}: the word(s) {', '.join(missing[:5])} "
                                                    "appear nowhere in the request, the history or the results. "
                                                    "Copy the user's exact words or a value from a tool result.",
                                   soft=True)
        return Verdict(True)

    def _check_ask(self, args: dict) -> Verdict:
        tool, params = args.get("tool_name"), args.get("params")
        if tool not in self.allowed or tool == ASK_TOOL:
            return Verdict(False, "ask", f"tool_name must be one of the installed tools, got {tool!r}.")
        if not isinstance(params, list) or not params or not all(isinstance(p, str) for p in params):
            return Verdict(False, "ask", "params must be a non-empty list of parameter names.")
        unknown = [p for p in params if p not in self.catalog.param_names(tool)]
        if unknown:
            return Verdict(False, "ask", f"{tool} has no parameter(s): {', '.join(unknown)}.")
        if len(params) > self.config.ask_max_params:
            return Verdict(False, "ask", f"name at most {self.config.ask_max_params} missing parameter(s).")
        return Verdict(True)


def annotate_result(catalog: Catalog, name: str, result):
    """Add a short note to a write result that did not take effect, so the model does not assume success."""
    if isinstance(result, dict) and result.get("ok") is True and result.get("done") is False \
            and catalog.kind(name) == "write":
        result = dict(result)
        result["note"] = "nothing was changed; do not repeat this call with the same arguments."
    return result
