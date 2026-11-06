"""Architecture review upgrades: candidate selection (U1), plan step (U2 + U5), grounding check (U4c)."""
import json
from pathlib import Path

from conftest import needs_data

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.plan import choose_plan, parse_plan, plan_schema, plan_text
from lifemate.agent.select import SelectConfig, select
from lifemate.config import load_config
from lifemate.guard import Guard, GuardConfig
from lifemate.guard.grounding import Grounding, fold
from lifemate.llm.base import Candidate, ScriptedLLM
from lifemate.prompt import IdIndex, PromptBuilder
from lifemate.runtime.pipeline import run_split
from lifemate.scoring.evaluate import evaluate


def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def test_vote_majority_and_tie_breaks():
    a, b = _call("x.a"), _call("x.b")
    chosen, info = select([Candidate(a), Candidate(b), Candidate(b)])
    assert chosen.text == b and info["votes"] == 2
    chosen, _ = select([Candidate(a, -1.0), Candidate(b, -0.1), Candidate("garbage")])
    assert chosen.text == a  # tie: greedy first
    chosen, _ = select([Candidate(a, -1.0), Candidate(b, -0.1)], config=SelectConfig(tie_break="logprob"))
    assert chosen.text == b
    chosen, info = select([Candidate("garbage"), Candidate("nope")])
    assert chosen.text == "garbage" and info["valid"] == 0


def test_plan_parse_and_vote():
    act = plan_text("gọi cho mẹ", "act", ["phone.call"])
    none = plan_text("", "none", [])
    assert parse_plan(act) == {"request": "gọi cho mẹ", "mode": "act", "calls": ["phone.call"]}
    assert parse_plan('{"mode": "maybe"}') is None
    other = plan_text("gọi mẹ", "act", ["phone.call"])
    plan, _, info = choose_plan([Candidate(none), Candidate(act), Candidate(other)])
    assert plan["mode"] == "act" and plan["request"] == "gọi cho mẹ" and info["votes"] == 2


def test_grounding_folds_marks():
    g = Grounding(["Gọi cho Nguyễn Văn Đức nhé"])
    assert fold("Đức") == "duc"
    assert g.missing("nguyen van duc") == [] and g.missing("Trần Đức") == ["tran"]
    assert g.missing("USD") == [] and g.missing("0912 345 678") == []  # codes and numbers are not checked
    g.add({"name": "Lê Thị Hoa"})
    assert g.missing("Hoa") == []


@needs_data
def test_plan_schema_lists_installed_tools(train):
    split, catalog, _ = train
    s = split.samples[0]
    schema = plan_schema(catalog, s["context"]["installed_apps"])
    assert schema["properties"]["calls"]["items"]["enum"] == catalog.installed_tools(s["context"]["installed_apps"])
    assert list(schema["properties"]) == ["request", "mode", "calls"]


@needs_data
def test_guard_filter_drops_hard_failures(train):
    split, catalog, zaic = train
    s = next(s for s in split.samples if "sms" in s["context"]["installed_apps"] and not s.get("history"))
    env = zaic.tool_env(s["id"])
    guard = Guard(catalog, s["context"]["installed_apps"], env.validate, IdIndex(), GuardConfig())
    bad, good = _call("nope.tool"), _call("stop")
    chosen, info = select([Candidate(bad), Candidate(bad), Candidate(good)], guard)
    assert chosen.text == good and info["filtered"] == 2
    assert guard.last_rejected is None  # peek() leaves the guard unchanged
    # the loop picks among candidates the same way, and the plan becomes the first assistant message
    conv = PromptBuilder(catalog).build(s, {}, ["x"])
    llm = ScriptedLLM([[plan_text("x", "none", []), plan_text("x", "none", [])], [bad, good]])
    trace = run_agent(conv, lambda m: llm.candidates(m, None, 2), env, guard, catalog, s["context"]["current_time"],
                      AgentConfig(), plan=lambda m: llm.candidates(m, None, 2))
    assert trace.plan["plan"]["mode"] == "none" and trace.stop_reason == "stop"
    assert trace.steps[0]["vote"]["filtered"] == 1
    assert json.loads(conv.messages()[2]["content"])["mode"] == "none"
    assert env.get_tool_calls() == []


@needs_data
def test_oracle_pipeline_with_all_switches(train, dev_ids, tmp_path):
    split, _, _ = train
    path = Path(__file__).resolve().parents[1] / "configs" / "oracle.yaml"
    config = load_config(path, ["plan.enabled=true", "agent.candidates=3", "guard.check_grounding=true",
                                "plan.stop_on_none=true", "agent.adaptive=true", "guard.snap=true",
                                "verifier.enabled=true", "agent.rules=[]"])  # plumbing bound: no rule layer
    lines = run_split(config, split.split_dir, tmp_path / "sub.jsonl", dev_ids)
    assert evaluate(split, lines, dev_ids)["summary"]["score"] == 1.0
