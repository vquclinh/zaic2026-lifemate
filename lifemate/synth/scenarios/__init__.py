"""Scenario samples (synthetic data, steps B and C): new requests for apps that train does not use, labelled by
running a small gold program in the simulator.

A template is a function of a Ctx. It installs the apps it needs (with states it generates), reads them to write the
spoken request, and makes the gold calls through `ctx.call` / `ctx.ask`, which run in the base runtime, so every ID
comes from a real tool result and the label is the organisers' logic by construction. The rest of the sample (time,
user profile, history, the other installed apps and their states) comes from a *carrier*: a train_fit sample whose
own final request is dropped. Its history is unrelated to the new request, as in train samples whose history is
small talk or older tasks.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from ..augment import ASK, Base, remove_apps, used_apps
from .vi import REPAIRS, WITHDRAW, Voice, iso


class Skip(Exception):
    """The template cannot be used with this carrier or this draw."""


@dataclass
class Template:
    name: str
    app: str  # the app the scenario is about
    fn: Callable
    weight: float = 1.0
    kind: str = "act"  # act | ask | none (what the gold usually is; the program decides)


REGISTRY: list[Template] = []


def template(app: str, weight: float = 1.0, kind: str = "act"):
    def deco(fn):
        REGISTRY.append(Template(fn.__name__, app, fn, weight, kind))
        return fn
    return deco


class Ctx:
    def __init__(self, base: Base, pool: dict, carrier: dict, rng: random.Random, sample_id: str,
                 app_tools: dict, holdout=(), voice: int = 2, disfluent: float = 0.0, drng: random.Random | None = None):
        self.base = base
        self.pool = pool
        self.rng = rng
        self.id = sample_id
        self.app_tools = app_tools
        self.sample = copy.deepcopy(carrier)
        self.state = copy.deepcopy(base.states[carrier["id"]])
        remove_apps(self.sample, self.state, set(holdout) - used_apps(carrier))
        self.carrier_id = carrier["id"]
        self.now = datetime.fromisoformat(self.sample["context"]["current_time"])
        self.profile = self.sample["context"].get("user_profile") or {}
        self.voice = Voice(rng, voice, disfluent, drng)
        self.session = None
        self.calls: list[dict] = []
        self.results: list[dict] = []
        self.text: str | None = None
        self.allow_noop = False
        self.new_apps: list[str] = []
        self.authored = False  # round 4: the history was written with the request (Ctx.past), not the carrier's
        self.noise: list[str] = []  # round 4: the kinds of noise a hand-written request carries (Ctx.say_as)

    # -- apps ---------------------------------------------------------------------------------------
    def installed(self, app: str) -> bool:
        return app in self.sample["context"]["installed_apps"]

    def install(self, app: str, state) -> None:
        if self.session is not None:
            raise RuntimeError("install apps before the first call")
        tools = self.app_tools[app]
        self.sample["context"]["installed_apps"][app] = {"tools": list(tools)}
        self.state[app] = copy.deepcopy(state)
        self.state["_meta"]["tools"] = sorted(set(self.state["_meta"].get("tools", [])) | set(tools))
        if app not in self.new_apps:
            self.new_apps.append(app)

    def uninstall(self, app: str) -> None:
        if app in used_apps(self.sample_history_only()):
            raise Skip(f"the history uses {app}")
        self.sample["context"]["installed_apps"].pop(app, None)
        self.state.pop(app, None)
        self.state["_meta"]["tools"] = [t for t in self.state["_meta"].get("tools", []) if t.split(".")[0] != app]

    def sample_history_only(self) -> dict:
        return {"history": self.sample.get("history") or [], "label": {"tool_calls": []}}

    def require(self, *apps: str) -> None:
        """Make sure `apps` are installed: the carrier's own, or a state taken from another train sample."""
        for app in apps:
            if not self.installed(app):
                if not self.pool.get(app):
                    raise Skip(f"no state for {app}")
                self.install(app, self.rng.choice(self.pool[app]))

    def get(self, app: str):
        """The app's current state (read it to write the request; do not change it)."""
        if self.session is not None:
            return self.session.states.get(app)
        return self.state.get(app)

    # -- gold program ---------------------------------------------------------------------------------
    def _session(self):
        if self.session is None:
            self.session = self.base.session(self.id, self.state)
        return self.session

    def call(self, tool: str, /, **arguments):
        arguments = {k: v for k, v in arguments.items() if v is not None}
        result = self._session().call(tool, arguments)
        if result.get("ok") is False:
            raise Skip(f"gold call rejected: {tool} {result.get('error')}")
        if result.get("done") is False and not self.allow_noop:
            raise Skip(f"gold call did nothing: {tool} {result.get('message')}")
        self.calls.append({"name": tool, "arguments": copy.deepcopy(arguments)})
        self.results.append(copy.deepcopy(result))
        return result

    def past(self, user: str, reply: str, *calls: tuple[str, dict]) -> list[dict]:
        """An earlier turn of this conversation, written with the request (round 4): what the user said, the calls the
        assistant made (run now, so their effects are already in the state the request starts from, as in train) and its
        reply. The first such turn replaces the carrier's history, which is unrelated to the request. Returns the results."""
        if self.calls:
            raise RuntimeError("history turns come before the request's calls")
        if not self.authored:
            self.sample["history"] = []
            self.authored = True
        session = self.base.session(self.id, self.state)
        made, results = [], []
        for tool, arguments in calls:
            arguments = {k: v for k, v in arguments.items() if v is not None}
            result = session.call(tool, arguments)
            if result.get("ok") is False or result.get("done") is False:
                raise Skip(f"history call failed: {tool} {result.get('error') or result.get('message')}")
            made.append({"name": tool, "arguments": copy.deepcopy(arguments)})
            results.append(copy.deepcopy(result))
        turn_no = sum(t.get("role") == "user" for t in self.sample["history"]) + 1
        self.sample["history"].append({"role": "user", "audio": f"audio/{self.id}/{self.id}_u{turn_no}.wav", "audio_text": user})
        turn = {"role": "assistant", "text": reply}
        if made:
            turn["tool_calls"], turn["tool_results"] = made, results
        self.sample["history"].append(turn)
        self.state = {app: (st if app == "_meta" else copy.deepcopy(session.states.get(app, st))) for app, st in self.state.items()}
        self.session = None
        return results

    def ask(self, tool: str, param: str) -> None:
        """Every gold ask in train names exactly one missing parameter (217 of 217), so a template asks for one."""
        self.call(ASK, tool_name=tool, params=[param])

    # -- text ---------------------------------------------------------------------------------------
    def say(self, core: str, wrap: bool = True) -> None:
        self.text = self.voice.wrap(core) if wrap else core

    def say_as(self, variants: dict, *noise: str) -> None:
        """A hand-written request (round 4): `variants` maps a region (north, central, south) to the ways a speaker of that
        region says it, written whole (opening, particles, pronouns, noise); one is drawn for this speaker's region. `noise`
        names the kinds of noise the text carries (filler, repair, drop, replace, keep, afterthought, english...)."""
        options = variants.get(self.voice.region) or [v for vs in variants.values() for v in vs]
        text = " ".join(self.rng.choice(options).split())
        self.text = text[:1].upper() + text[1:]
        self.noise = list(noise)

    def pick(self, *options):
        return self.rng.choice(options)

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def iso(self, dt: datetime) -> str:
        return iso(dt)

    # -- result -------------------------------------------------------------------------------------
    def build(self, template_name: str, withdraw: bool = False) -> tuple[dict, dict]:
        if not self.text:
            raise Skip("no request text")
        sample = self.sample
        text = self.text
        session = self._session()
        before = copy.deepcopy(self.state)
        calls, results = self.calls, self.results
        if withdraw:
            text = text.rstrip(".!?") + self.rng.choice(WITHDRAW)
            calls, results = [], []
            session = self.base.session(self.id, self.state)
        changed = {app: st for app, st in session.states.items() if st != before.get(app)} if calls else {}
        sample["id"] = self.id
        sample["audio"] = f"audio/{self.id}/{self.id}.wav"
        sample["audio_text"] = text
        sample["label"] = {"tool_calls": calls, "tool_results": results, "final_state": changed}
        sample["source_id"] = self.id
        sample["carrier_id"] = self.carrier_id
        sample["synth"] = {"template": template_name, "apps": self.new_apps, "withdraw": withdraw}
        marks = list(self.voice.marks) + (["repair"] if any(r in text for r in REPAIRS) else [])
        if self.voice.disfluent and marks:
            sample["synth"]["disfluent"] = marks
        if self.authored:
            sample["synth"]["history"] = "authored"
        if self.noise:
            sample["synth"]["noise"] = list(self.noise)
        state = copy.deepcopy(self.state)
        state["_meta"] = dict(state["_meta"], question_id=self.id)
        return sample, state


@dataclass
class Generated:
    samples: list = field(default_factory=list)
    states: dict = field(default_factory=dict)
    skipped: dict = field(default_factory=dict)
