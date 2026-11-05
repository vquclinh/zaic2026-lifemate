"""Ask threshold on the plan step (round 6): P(act / ask / none) from top log-probabilities, the switch to a forced
"ask" plan in the loop, the vLLM token bookkeeping and the offline threshold sweep (eval/ask_threshold.py)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.plan import mode_probs, plan_text
from lifemate.llm.base import Candidate, OracleLLM, ScriptedLLM
from lifemate.llm.vllm_backend import VLLMBackend

ROOT = Path(__file__).resolve().parents[1]


def _plan_candidate(mode: str, probs: dict, request: str = "nhắc tôi") -> Candidate:
    """A decoded plan split into tokens the way a BPE tokenizer would, with the mode value as one token."""
    text = plan_text(request, mode, ["sys.ask_missing_info"] if mode == "ask" else ["reminders.create"])
    head, tail = text.split(f'"mode": "{mode}')
    tokens = [head[:2], head[2:-2], head[-2:], '"mode', '": "', mode, tail]
    top = [[(t, 0.0)] for t in tokens]
    top[5] = [(m, math.log(p)) for m, p in probs.items()]
    assert "".join(tokens) == text
    return Candidate(text, tokens=tokens, top=top)


def test_mode_probs_reads_the_mode_token():
    c = _plan_candidate("act", {"act": 0.6, "ask": 0.3, "none": 0.05, "a": 0.05})
    p = mode_probs(c)
    assert p["act"] == pytest.approx(0.6 / 0.95) and p["ask"] == pytest.approx(0.3 / 0.95)
    assert p["mass"] == pytest.approx(0.95)  # "a" fits act and ask: left out
    assert mode_probs(Candidate(c.text)) is None  # no top log-probabilities


def test_mode_probs_when_one_token_holds_the_quote_and_the_mode():
    text = plan_text("x", "ask", [])
    k = text.index('"mode": "') + len('"mode": ')
    tokens = [text[:k], '"ask', text[k + 4:]]
    top = [[(tokens[0], 0.0)], [('"ask', math.log(0.7)), ('"act', math.log(0.2)), ('"', math.log(0.1))],
           [(tokens[2], 0.0)]]
    p = mode_probs(Candidate(text, tokens=tokens, top=top))
    assert p["ask"] == pytest.approx(0.7 / 0.9) and p["none"] == 0.0


class _Conv:
    def __init__(self):
        self.actions = []

    def messages(self):
        return [{"role": "user", "content": "x"}]

    def add_action(self, text):
        self.actions.append(text)


def _run(threshold, probs, mode="act"):
    conv, asked = _Conv(), []
    stop = json.dumps({"name": "stop", "arguments": {}})
    llm = ScriptedLLM([stop])
    forced = plan_text("nhắc tôi", "ask", ["sys.ask_missing_info"])

    def plan_ask(messages):
        asked.append(1)
        return [Candidate(forced)]

    trace = run_agent(conv, lambda m: llm.candidates(m, None, 1), env=None, guard=SimpleNamespace(snapper=None),
                      catalog=None, now="", config=AgentConfig(filter_candidates=False, plan_ask_threshold=threshold),
                      plan=lambda m: [_plan_candidate(mode, probs)], plan_ask=plan_ask)
    return trace, conv, asked


def test_loop_switches_to_ask_at_the_threshold():
    probs = {"act": 0.65, "ask": 0.35}
    trace, conv, asked = _run(0.3, probs)
    assert asked and trace.plan["plan"]["mode"] == "ask" and trace.plan["switched"]["from"]["mode"] == "act"
    assert json.loads(conv.actions[0])["mode"] == "ask"  # the forced plan is what the executor sees
    assert trace.plan["mode_probs"]["ask"] == pytest.approx(0.35)
    trace, conv, asked = _run(0.4, probs)
    assert not asked and trace.plan["plan"]["mode"] == "act" and "switched" not in trace.plan
    trace, _, asked = _run(None, probs)  # off: probabilities are still recorded, nothing is switched
    assert not asked and trace.plan["mode_probs"]["act"] == pytest.approx(0.65)
    trace, _, asked = _run(0.0, {"ask": 0.9, "act": 0.1}, mode="ask")  # already asks: decoded once
    assert not asked and trace.plan["plan"]["mode"] == "ask"


def test_oracle_follows_a_forced_mode():
    oracle = OracleLLM([{"name": "reminders.create", "arguments": {}}])
    schema = {"properties": {"mode": {"enum": ["ask"]}}}
    assert json.loads(oracle.candidates([], schema)[0].text)["mode"] == "ask"
    schema = {"properties": {"mode": {"enum": ["act", "ask", "none"]}}}
    assert json.loads(oracle.candidates([], schema)[0].text)["mode"] == "act"


def test_vllm_collect_keeps_tokens_and_alternatives():
    backend = object.__new__(VLLMBackend)
    backend.tokenizer = SimpleNamespace(decode=lambda ids: f"<{ids[0]}>")
    lp = lambda value, text=None: SimpleNamespace(logprob=value, decoded_token=text)  # noqa: E731
    out = SimpleNamespace(text='"act"', token_ids=[1, 2], cumulative_logprob=-0.4,
                          logprobs=[{1: lp(-0.1, '"'), 7: lp(-2.5, "x")}, {2: lp(-0.3, "act"), 3: lp(-1.4)}])
    c = backend.collect([SimpleNamespace(outputs=[out])], top=True)[0]
    assert c.tokens == ['"', "act"] and c.top[1] == [("act", -0.3), ("<3>", -1.4)]
    assert c.logprob == pytest.approx(-0.2)
    assert backend.collect([SimpleNamespace(outputs=[out])])[0].tokens is None


def _write_run(path: Path, rows: list[dict], plans: dict):
    (path / "logs").mkdir(parents=True)
    (path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for sid, plan in plans.items():
        (path / "logs" / f"{sid}.json").write_text(json.dumps({"id": sid, "trace": {"plan": plan}}))


def test_threshold_sweep_from_saved_runs(tmp_path):
    # s1: did not ask, asking fixes it (P(ask) 0.4); s2: acting was right, asking hurts (P(ask) 0.1);
    # s3: already asked (never switched)
    base_rows = [{"id": "s1", "score": 0.0, "subtype": "did_not_ask"}, {"id": "s2", "score": 1.0, "subtype": None},
                 {"id": "s3", "score": 1.0, "subtype": None}]
    act = lambda: {"plan": {"mode": "act"}}  # noqa: E731
    _write_run(tmp_path / "base", base_rows, {"s1": act(), "s2": act(), "s3": {"plan": {"mode": "ask"}}})
    ask_rows = [{"id": "s1", "score": 1.0}, {"id": "s2", "score": 0.0}, {"id": "s3", "score": 1.0}]
    switched = lambda p: {"plan": {"mode": "ask"}, "switched": {"from": {"mode": "act"}},  # noqa: E731
                          "mode_probs": {"act": 1 - p, "ask": p, "none": 0.0, "mass": 1.0}}
    _write_run(tmp_path / "askall", ask_rows, {"s1": switched(0.4), "s2": switched(0.1),
                                               "s3": {"plan": {"mode": "ask"},
                                                      "mode_probs": {"act": 0.1, "ask": 0.9, "none": 0.0}}})
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "eval/ask_threshold.py"), "--set", "dev", str(tmp_path / "base"),
                        str(tmp_path / "askall"), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    choice = json.loads((out / "choice.json").read_text())["dev"]
    assert choice["threshold"] == pytest.approx(0.4)  # switches s1 only
    assert choice["dev"]["delta"] == pytest.approx(1 / 3) and choice["dev"]["switched"] == 1
    report = (out / "report.md").read_text()
    assert "ceiling (best of the two per sample) 1.0000" in report and "first plan differs" in report
