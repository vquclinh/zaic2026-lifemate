"""Round 4: the held-out invented apps (lifemate/synth/v4_catalog.py), their templates (scenarios/v4_heldout.py), the label
checker (scripts/lint_labels.py) and the habit classifier of the gate (eval/habits.py)."""
import ast
import importlib.util
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from conftest import needs_data

ROOT = Path(__file__).resolve().parents[1]
ASK = "sys.ask_missing_info"


def _module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v4_catalog_matches_the_simulator_code():
    from lifemate.synth.invented_catalog import INVENTED_DIR
    from lifemate.synth.v4_catalog import V4_HELDOUT, v4_catalog
    apps = v4_catalog()["apps"]
    assert set(V4_HELDOUT) <= {a["id"] for a in apps}
    for app in apps:
        tree = ast.parse((INVENTED_DIR / f"{app['id']}.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        methods = {f.name: ([a.arg for a in f.args.args[1:]], [d.id for d in f.decorator_list if isinstance(d, ast.Name)])
                   for f in cls.body if isinstance(f, ast.FunctionDef)}
        tools = {t["name"].split(".", 1)[1]: t for t in app["tools"]}
        assert set(tools) == {m for m, (_, deco) in methods.items() if {"read", "write"} & set(deco)}, app["id"]
        for name, tool in tools.items():
            args, deco = methods[name]
            assert tool["kind"] in deco, tool["name"]
            params = set(tool["parameters"]["properties"])
            assert params <= set(args), tool["name"]
            assert set(tool["parameters"]["required"]) <= params, tool["name"]
            for p in tool["parameters"]["properties"].values():
                assert "x-ref" not in p or p["x-ref"].split(".")[0] == app["id"], tool["name"]


def test_v4_apps_stay_away_from_the_held_out_train_apps():
    from lifemate.synth.invented_catalog import INVENTED_APPS
    from lifemate.synth.v4_catalog import V4_APPS
    holdout = {x.strip() for x in (ROOT / "eval/splits/holdout_apps.txt").read_text().splitlines() if x.strip()}
    assert not set(V4_APPS) & holdout
    assert not set(V4_APPS) & set(INVENTED_APPS), "a round-4 app must be new"
    source = (ROOT / "lifemate/synth/scenarios/v4_heldout.py").read_text(encoding="utf-8")
    assert not [a for a in holdout if f'"{a}' in source]


def test_every_held_out_template_has_a_habit():
    from lifemate.synth.scenarios import REGISTRY
    from lifemate.synth.scenarios.v4_heldout import HABITS
    from lifemate.synth.v4_catalog import V4_HELDOUT
    names = {t.name for t in REGISTRY if t.app in V4_HELDOUT}
    assert names == set(HABITS)
    assert {h for h, _ in HABITS.values()} == {"plain", "noise", "ask", "read_first", "source", "reuse"}
    assert {t.app for t in REGISTRY if t.app in V4_HELDOUT} == set(V4_HELDOUT)


def test_spoken_names_are_found_by_the_app_searches():
    from lifemate.synth.augment import fold
    from lifemate.synth.scenarios import v4_heldout as m
    for name, address, spoken in m.EV_STATIONS + m.POOLS:
        assert fold(spoken) in fold(name + " " + address), name
    for name, spoken in m.STOPS:
        assert fold(spoken) in fold(name), name
    for name, _, spoken in m.CAKES:
        assert fold(spoken) in fold(name), name


def test_habit_classifier_sorts_the_four_habits(tmp_path):
    from lifemate.io.catalog import Catalog
    from lifemate.synth.v4_catalog import v4_catalog
    habits = _module(ROOT / "eval/habits.py")
    data = v4_catalog()
    data["apps"].append({"id": "sys", "tools": [{"name": ASK, "kind": "meta", "parameters": {"type": "object", "properties": {
        "tool_name": {"type": "string"}, "params": {"type": "array"}}}}]})
    catalog = Catalog(data)
    find = {"name": "ev_charging.find_chargers", "arguments": {"near": "Gigamall"}}
    found = {"ok": True, "chargers": [{"id": "ev_1"}, {"id": "ev_2"}]}
    ask = {"name": ASK, "arguments": {"tool_name": "ev_charging.reserve", "params": ["charger_id"]}}
    reserve = {"name": "ev_charging.reserve", "arguments": {"charger_id": "ev_1", "start": "2026-10-01T18:00:00+07:00"}}

    def sample(template, gold, history=()):
        return {"synth": {"template": template}, "label": {"tool_calls": gold}, "history": list(history)}

    assert habits.classify(sample("ev_reserve_which", [find, ask]), [find, reserve], [found, {}], catalog) == "ask"
    assert habits.classify(sample("ev_reserve", [find, reserve]), [find, ask], [found, {}], catalog) == "ask"
    guessed = dict(reserve, arguments=dict(reserve["arguments"], charger_id="ev_9"))
    assert habits.classify(sample("ev_reserve", [find, reserve]), [find, guessed], [found, {}], catalog) == "read_first"
    near_home = dict(find, arguments={"near": "Láng Hạ"})
    assert habits.classify(sample("ev_near_home", [near_home, reserve]), [find, reserve], [found, {}], catalog) == "source"
    start = {"name": "ev_charging.start_charging", "arguments": {"charger_id": "ev_1", "target_percent": 80}}
    hist = [{"role": "user", "audio_text": "giữ trụ"}, {"role": "assistant", "text": "Đã giữ.", "tool_calls": [find, reserve],
                                                      "tool_results": [found, {"ok": True}]}]
    assert habits.classify(sample("ev_charge_kept", [start], hist), [find, start], [found, {}], catalog) == "reuse"
    assert habits.classify(sample("ev_charge_kept", [start], hist), [dict(start, arguments={"charger_id": "ev_1"})], [{}],
                           catalog) == "reuse"
    assert habits.classify(sample("ev_reserve", [find, reserve]),
                           [find, dict(reserve, arguments=dict(reserve["arguments"], start="2026-10-01T19:00:00+07:00"))],
                           [found, {}], catalog) == "other"


def _make(split_dir, out, n, seed):
    subprocess.run([sys.executable, str(ROOT / "scripts/make_scenarios.py"), "--base", str(split_dir),
                    "--ids", str(ROOT / "eval/splits/train_dev.txt"), "--holdout", str(ROOT / "eval/splits/holdout_apps.txt"),
                    "--set", "v4eval", "--eval", "--per-app", "--n", str(n), "--seed", str(seed), "--withdraw", "0.03",
                    "--name", "v4", "--out", str(out)], check=True, capture_output=True)
    return [json.loads(x) for x in (out / "v4" / "v4.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


@needs_data
def test_held_out_set_follows_the_train_conventions_and_replays(train, tmp_path):
    from lifemate.asr import GoldASR, transcribe_sample
    from lifemate.config import load_config
    from lifemate.io.dataset import Split
    from lifemate.runtime.pipeline import Agent
    from lifemate.scoring.scorer import Scorer
    from lifemate.synth.v4_catalog import V4_HELDOUT
    from lifemate.training.trajectories import gold_trajectory
    split, _, _ = train
    rows = _make(split.split_dir, tmp_path, 320, 11)
    lint = _module(ROOT / "scripts/lint_labels.py")
    report = lint.lint_split(tmp_path / "v4")
    assert report["samples_with_errors"] == 0, {r: v["examples"] for r, v in report["rules"].items() if v["count"]}
    apps = Counter(a for r in rows for a in r["synth"]["apps"] if a in V4_HELDOUT)
    assert set(apps) == set(V4_HELDOUT) and min(apps.values()) >= 20, apps
    kinds = Counter("none" if not r["label"]["tool_calls"] else "ask" if r["label"]["tool_calls"][-1]["name"] == ASK else "act"
                    for r in rows)
    assert kinds["ask"] >= 20 and kinds["none"] >= 5, kinds
    assert sum(r["synth"].get("history") == "authored" for r in rows) >= 20
    assert {n for r in rows for n in r["synth"].get("noise", [])} >= {"repair", "drop", "replace", "keep", "afterthought"}
    for r in (r for r in rows if r["synth"].get("history") == "authored"):  # written with the request, not the carrier's
        turns = r["history"]
        assert [t["role"] for t in turns] == ["user", "assistant"] * (len(turns) // 2)
        assert all(t["audio"].startswith(f"audio/{r['id']}/") for t in turns if t["role"] == "user")
        assert all(len(t.get("tool_calls") or []) == len(t.get("tool_results") or []) for t in turns if t["role"] == "assistant")
    synth = Split.load(tmp_path / "v4")
    config = load_config(None, ["llm.kind=oracle", "guard.enabled=false", "plan.enabled=true", "runtime.log_dir=null"])
    agent = Agent(config, synth, None)
    scorer = Scorer(agent.zaic, agent.catalog)
    for s in synth.samples:
        row, record = gold_trajectory(agent, scorer, s, transcribe_sample(GoldASR(s), synth, s, nbest=1), "reference")
        assert row is not None, (s["id"], s["synth"]["template"], record.get("error"))


@needs_data
def test_train_labels_have_only_the_known_exceptions(train):
    """The checker on the organisers' own labels: the few exceptions measured in round 3 and nothing more."""
    split, _, _ = train
    lint = _module(ROOT / "scripts/lint_labels.py")
    report = lint.lint_split(split.split_dir)
    rules = {r: v["count"] for r, v in report["rules"].items()}
    assert rules["ask_last"] == rules["ask_one"] == rules["schema"] == rules["replay"] == 0, rules
    assert rules["id_source"] <= 3 and rules["reread"] <= 3, rules
