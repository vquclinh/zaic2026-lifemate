"""Round-3 contrastive templates (lifemate/synth/scenarios/hard_v3.py, make_scenarios.py --set hard)."""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from conftest import needs_data

ROOT = Path(__file__).resolve().parents[1]
ASK = "sys.ask_missing_info"
# templates whose request can meet a state that asks for one parameter
ASKS = {"h3_appliance_stop", "h3_note_append", "h3_reminder_pick", "h3_contact_reach", "h3_missing_value",
        "h3_library_reserve", "h3_loyalty_redeem"}
# templates whose condition can be false, leaving only the reads
READS_ONLY = {"h3_appliance_stop", "h3_bank_condition", "h3_bill_wallet", "h3_device_if", "h3_door_check",
              "h3_flight_pick", "h3_loyalty_redeem", "h3_weather_branch"}


def test_hard_templates_stay_off_the_held_out_apps():
    from lifemate.synth.scenarios import REGISTRY, hard_v3
    holdout = {x.strip() for x in (ROOT / "eval/splits/holdout_apps.txt").read_text().splitlines() if x.strip()}
    hard = [t for t in REGISTRY if t.name.startswith(hard_v3.HARD)]
    assert len(hard) >= 20
    assert not {t.app for t in hard} & holdout
    source = (ROOT / "lifemate/synth/scenarios/hard_v3.py").read_text(encoding="utf-8")
    assert not [a for a in holdout if f'"{a}' in source]


def _make(split_dir, out, n, seed):
    subprocess.run([sys.executable, str(ROOT / "scripts/make_scenarios.py"), "--base", str(split_dir),
                    "--ids", str(ROOT / "eval/splits/train_fit_seen.txt"), "--holdout", str(ROOT / "eval/splits/holdout_apps.txt"),
                    "--set", "hard", "--n", str(n), "--seed", str(seed), "--withdraw", "0", "--name", "hard", "--out", str(out)],
                   check=True, capture_output=True)
    return [json.loads(x) for x in (out / "hard" / "hard.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


@needs_data
def test_hard_templates_draw_both_outcomes(train, tmp_path):
    split, _, _ = train
    rows = _make(split.split_dir, tmp_path, 900, 5)
    shapes = defaultdict(Counter)
    for r in rows:
        calls = r["label"]["tool_calls"]
        assert all(c["name"] != ASK or len(c["arguments"]["params"]) == 1 for c in calls)
        writes = [c for c in calls if c["name"] != ASK and not c["name"].split(".")[1].startswith(("list", "get", "search", "my_"))]
        shapes[r["synth"]["template"]]["ask" if calls and calls[-1]["name"] == ASK else "write" if writes else "reads"] += 1
    for name in ASKS:
        assert shapes[name]["ask"] and shapes[name]["write"], (name, shapes[name])
    for name in READS_ONLY:
        assert shapes[name]["reads"] and shapes[name]["write"], (name, shapes[name])


@needs_data
def test_hard_samples_replay_in_the_train_runtime(train, tmp_path):
    from lifemate.asr import GoldASR, transcribe_sample
    from lifemate.config import load_config
    from lifemate.io.dataset import Split
    from lifemate.runtime.pipeline import Agent
    from lifemate.scoring.scorer import Scorer
    from lifemate.training.trajectories import gold_trajectory
    split, _, _ = train
    _make(split.split_dir, tmp_path, 150, 9)
    synth = Split.load(tmp_path / "hard")
    config = load_config(None, ["llm.kind=oracle", "guard.enabled=false", "plan.enabled=true", "runtime.log_dir=null"])
    agent = Agent(config, synth, None)
    scorer = Scorer(agent.zaic, agent.catalog)
    for s in synth.samples:
        row, record = gold_trajectory(agent, scorer, s, transcribe_sample(GoldASR(s), synth, s, nbest=1), "reference")
        assert row is not None, (s["id"], s["synth"]["template"], record.get("error"))
