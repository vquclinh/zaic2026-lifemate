"""eval/real_gain.py: requests pooled over dev and unseen, gains by tier."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import real_gain as R


def run(tmp_path, name, rows):
    d = tmp_path / name
    d.mkdir()
    (d / "scores.jsonl").write_text("".join(json.dumps({"id": i, "score": s}) + "\n" for i, s in rows.items()))
    return d


def test_tiers_follow_the_id():
    assert R.tier("train_0499") == "easy" and R.tier("train_0500") == "hard" and R.tier("public_0712") == "hard"


def test_gain_pools_requests_and_splits_tiers(tmp_path):
    base = R.pooled([run(tmp_path, "bd", {"train_0010": 1, "train_0600": 0}), run(tmp_path, "bu", {"train_0900": 1, "train_1200": 0.5})])
    new = R.pooled([run(tmp_path, "nd", {"train_0010": 1, "train_0600": 1}), run(tmp_path, "nu", {"train_0900": 0, "train_1200": 1})])
    g = R.gain(base, new)
    assert g["all"]["n"] == 4 and abs(g["all"]["gain"] - 100 * 0.5 / 4) < 1e-9
    assert g["hard"]["n"] == 3 and g["hard"]["better"] == 2 and g["hard"]["worse"] == 1
    assert g["easy"]["gain"] == 0 and g["easy"]["better"] == g["easy"]["worse"] == 0
    assert R.line("x", g).startswith("| x | 75.00 (+12.50")


def test_an_id_in_two_runs_or_other_requests_are_refused(tmp_path):
    a = run(tmp_path, "a", {"train_0600": 1})
    with pytest.raises(AssertionError):
        R.pooled([a, a])
    with pytest.raises(AssertionError):
        R.gain({"train_0600": 1}, {"train_0601": 1})
