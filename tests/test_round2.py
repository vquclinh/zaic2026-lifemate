"""Round-2 review upgrades: adaptive voting, verifier for split votes, name snapping, LoRA roles in the config."""
import json

from conftest import needs_data

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.select import AdaptiveConfig, adaptive_select, majority_confidence
from lifemate.agent.verifier import QUESTION, rerank
from lifemate.config import load_config
from lifemate.guard import Guard, GuardConfig
from lifemate.guard.snapping import Snapper
from lifemate.llm.base import Candidate, ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder


def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def test_majority_confidence():
    assert majority_confidence(3, 0) == 15 / 16  # three agreeing candidates pass a 0.9 threshold
    assert majority_confidence(2, 1) == 11 / 16
    assert majority_confidence(5, 1) > 0.9 > majority_confidence(4, 2)


def _drawer(texts):
    calls = []

    def draw(n, start):
        calls.append((n, start))
        return [Candidate(t) for t in texts[start:start + n]]
    return draw, calls


def test_adaptive_stops_early_when_candidates_agree():
    a, b = _call("x.a"), _call("x.b")
    draw, calls = _drawer([a, a, a, b, b, b, b, b])
    candidates, chosen, info = adaptive_select(draw, adaptive=AdaptiveConfig(first=3, step=2, max=8))
    assert chosen.text == a and len(candidates) == 3 and calls == [(3, 0)] and info["rounds"] == 1


def test_adaptive_draws_more_on_a_split_vote():
    a, b = _call("x.a"), _call("x.b")
    draw, calls = _drawer([a, b, b, b, b, b, b, a])
    candidates, chosen, info = adaptive_select(draw, adaptive=AdaptiveConfig(first=3, step=2, max=8))
    assert chosen.text == b and calls == [(3, 0), (2, 3), (2, 5)] and info["votes"] == 6  # 4 to 1 is only 0.89
    assert info["confidence"] >= 0.9
    draw, calls = _drawer([a, b, a, b, a, b, a, b])
    candidates, chosen, info = adaptive_select(draw, adaptive=AdaptiveConfig(first=2, step=2, max=6))
    assert len(candidates) == 6 and info["rounds"] == 3 and chosen.text == a  # tie: greedy first


def test_verifier_reranks_leading_actions():
    a, b = _call("x.a"), _call("x.b")
    seen = []

    def verify(conversations):
        seen.extend(conversations)
        return [0.2, 0.9]
    index, scores = rerank([{"role": "user", "content": "hi"}], [Candidate(a), Candidate(b)],
                           {"top": [0, 1], "chosen": 0}, verify)
    assert index == 1 and scores == {"0": 0.2, "1": 0.9}
    assert seen[0][-2] == {"role": "assistant", "content": a} and seen[0][-1]["content"] == QUESTION


def test_snapper():
    s = Snapper()
    s.add([{"name": "Nguyễn Văn An", "email": "an@example.com"}, {"place": "Quán Cà Phê Mộc"}])
    assert s.snap("Nguyen Van An") == "Nguyễn Văn An"  # tone marks restored
    assert s.snap("Nguyễn Văn Anh") == "Nguyễn Văn An"  # one letter off
    assert s.snap("Nguyễn Văn An") is None and s.snap("Trần Thị Bích") is None
    assert s.snap("an@example.co") is None and s.snap("USD") is None and s.snap("Phòng 12") is None
    s.add({"name": "Nguyễn Văn Anh"})
    assert s.snap("Nguyễn Văn Anh") is None  # a known value is never changed
    assert s.snap("Nguyễn Văn Ann") is None  # two close known values: ambiguous, kept


def test_config_round2_sections():
    config = load_config(None, ["agent.adaptive=true", "verifier.enabled=true", "guard.snap=true",
                                "llm.args.roles={executor: [e1, e2]}"])
    assert config.agent.adaptive and config.verifier.enabled and config.guard.snap
    assert config.llm.args["roles"]["executor"] == ["e1", "e2"]


@needs_data
def test_loop_with_adaptive_vote_verifier_and_snapping(train):
    split, catalog, zaic = train
    s = next(s for s in split.samples if "contacts" in s["context"]["installed_apps"] and not s.get("history"))
    env = zaic.tool_env(s["id"])
    snapper = Snapper()
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig(), snapper=snapper)
    conv = PromptBuilder(catalog).build(s, {}, ["x"])
    a, b = _call("contacts.search", query="An"), _call("contacts.search", query="Bình")
    stop = _call("stop")
    llm = ScriptedLLM([[a, b], [b, a], [stop, stop]])
    trace = run_agent(conv, lambda m, n=2, start=0: llm.candidates(m, None, n, start), env, guard, catalog,
                      s["context"]["current_time"], AgentConfig(adaptive=AdaptiveConfig(first=2, step=2, max=4)),
                      verify=lambda convs: [0.1, 0.8])
    first = trace.steps[0]
    assert first["vote"]["rounds"] == 2 and "verifier" in first["vote"]
    assert first["name"] == "contacts.search" and trace.calls
    assert snapper.known  # the executed call's arguments and results feed the snapper
