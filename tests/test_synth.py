"""Synthetic data (step A): renamed worlds, ID renumbering, the zaic_tools shim and the replay check."""
import json
import random

from conftest import needs_data

from lifemate.synth.augment import TOKEN, map_ids, renumber_map, used_apps
from lifemate.synth.world import ASK, make_world

CATALOG = {"apps": [
    {"id": "calendar", "group": "planning", "tools": [
        {"name": "calendar.list_events", "kind": "read", "description": "Liệt kê sự kiện; dùng trước calendar.update_event",
         "parameters": {"type": "object", "properties": {"date": {"type": "string", "format": "date"}}, "required": []}},
        {"name": "calendar.update_event", "kind": "write", "description": "Sửa sự kiện",
         "parameters": {"type": "object", "properties": {
             "event_id": {"type": "string", "x-ref": "calendar.events"}, "start": {"type": "string"},
             "title": {"type": "string", "description": "tên mới; giữ nguyên nếu bỏ trống start"}},
             "required": ["event_id"], "x-one-of": [["start"], ["title"]]}}]},
    {"id": "sys", "group": "control", "tools": [
        {"name": ASK, "kind": "meta", "description": "Hỏi lại",
         "parameters": {"type": "object", "properties": {"tool_name": {"type": "string"},
                                                         "params": {"type": "array"}}, "required": ["tool_name"]}}]},
]}


def test_world_zero_is_the_identity():
    w = make_world(CATALOG, 0)
    assert w.catalog == CATALOG
    call = {"name": "calendar.update_event", "arguments": {"event_id": "evt_01"}}
    assert w.call(call) == call


def test_renamed_world_is_consistent():
    for index in range(1, 30):
        w = make_world(CATALOG, index, p=1.0)
        tools = {t["name"]: t for a in w.catalog["apps"] for t in a["tools"]}
        assert ASK in tools  # sys keeps its name
        new = w.tool("calendar.update_event")
        spec = tools[new]["parameters"]
        pmap = w.param_maps["calendar.update_event"]
        assert set(spec["properties"]) == set(pmap.values())
        assert spec["required"] == [pmap["event_id"]]
        assert spec["x-one-of"] == [[pmap["start"]], [pmap["title"]]]
        assert spec["properties"][pmap["event_id"]]["x-ref"] == f"{w.app_map['calendar']}.events"
        assert w.tool("calendar.update_event") in tools[w.tool("calendar.list_events")]["description"] \
            or new == "calendar.update_event"
        assert w.app_map["calendar"] == new.split(".")[0]
        ask = w.call({"name": ASK, "arguments": {"tool_name": "calendar.update_event", "params": ["start"]}})
        assert ask["arguments"] == {"tool_name": new, "params": [pmap["start"]]}
        aliases = w.aliases(["calendar.update_event"])
        assert aliases[new] == ["calendar.update_event", {v: k for k, v in pmap.items()}]
    assert len({make_world(CATALOG, i, p=1.0).tool("calendar.update_event") for i in range(1, 30)}) > 3


def test_renumbering_maps_composite_ids():
    sample = {"id": "train_0001", "history": []}
    state = {"_meta": {"question_id": "train_0001"},
             "food_delivery": {"restaurants": [{"id": "rest_01", "menu": [{"id": "rest_01_m1"}]}, {"id": "rest_02"}]},
             "contacts": {"contacts": [{"id": "c_01"}, {"id": "c_02"}, {"id": "c_03"}]}, "x": {"code": "MDXVN807923969"}}
    m = renumber_map(sample, state, random.Random(1))
    assert set(m) == {"rest_01", "rest_02", "c_01", "c_02", "c_03"}
    new = [int(m[f"c_0{i}"][2:]) for i in (1, 2, 3)]
    assert new == sorted(new) and len(set(new)) == 3
    out = map_ids(state, m)
    assert out["food_delivery"]["restaurants"][0]["menu"][0]["id"] == m["rest_01"] + "_m1"
    assert out["x"]["code"] == "MDXVN807923969" and out["_meta"]["question_id"] == "train_0001"
    assert TOKEN.fullmatch("light_living") is None


def test_used_apps_counts_the_app_asked_about():
    sample = {"history": [{"role": "assistant", "tool_calls": [{"name": "alarm.list", "arguments": {}}]}],
              "label": {"tool_calls": [{"name": ASK, "arguments": {"tool_name": "phone.call", "params": ["contact_id"]}}]}}
    assert used_apps(sample) == {"alarm", "phone"}


@needs_data
def test_synthetic_split_replays_in_the_base_runtime(train, tmp_path):
    from lifemate.asr import GoldASR, transcribe_sample
    from lifemate.config import load_config
    from lifemate.io.dataset import Split
    from lifemate.runtime.pipeline import Agent
    from lifemate.scoring.scorer import Scorer
    from lifemate.synth.augment import Base, Recipe, augment, distractor_pool
    from lifemate.synth.split import write_split
    from lifemate.training.trajectories import gold_trajectory
    split, _, _ = train
    from pathlib import Path
    fit = (Path(__file__).resolve().parents[1] / "eval" / "splits" / "train_fit.txt").read_text().split()[:60]
    base = Base.load(split.split_dir, fit)
    sources = base.samples(fit)
    pool = distractor_pool(base, fit)
    config = load_config(None, ["llm.kind=oracle", "guard.enabled=false", "plan.enabled=true", "runtime.log_dir=null",
                          "agent.rules=[]"])
    for w in (0, 1):
        world = make_world(base.catalog, w, p=0.9)
        rng = random.Random(w)
        samples, states = [], {}
        recipes = [Recipe(renumber=1.0, distract=1.0)] * len(sources) + [Recipe(negative=True)] * 10
        for source, recipe in zip(sources + sources[:10], recipes):
            sample, state, info = augment(base, source, world, rng, recipe, pool,
                                          f"w{w}{'n' if recipe.negative else ''}_{source['id']}")
            assert sample is not None or recipe.negative, info
            if sample is not None:
                samples.append(sample)
                states[sample["id"]] = state
        assert sum(1 for s in samples if not s["label"]["tool_calls"]) > 0
        root = write_split(tmp_path, f"synth_w{w}", samples, states, world.catalog, split.split_dir, split.name)
        synth = Split.load(root)
        agent = Agent(config, synth, None)
        scorer = Scorer(agent.zaic, agent.catalog)
        for s in synth.samples:
            row, record = gold_trajectory(agent, scorer, s, transcribe_sample(GoldASR(s), synth, s, nbest=1),
                                          "reference")
            assert row is not None, (s["id"], record.get("error"))
        if w:
            s = next(x for x in synth.samples if x["label"]["tool_calls"] and x["label"]["tool_calls"][0]["name"] != ASK)
            gold = s["label"]["tool_calls"][0]
            base_name = next(b for b, n in world.tool_map.items() if n == gold["name"])
            env = agent.zaic.tool_env(s["id"])
            if base_name != gold["name"]:
                assert "không có trong catalog" in env.call(base_name, {})["error"]
            assert env.call(gold["name"], gold["arguments"])["ok"] is True
            assert json.loads(json.dumps(env.get_tool_calls()))[-1]["name"] == gold["name"]
