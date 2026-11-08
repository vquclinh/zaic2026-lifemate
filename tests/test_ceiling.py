"""eval/ceiling.py (round 8) and the measurement mode of the rollouts: ceiling, majority, unanimous errors, the
step-level voting run, and measurement rows never becoming training data."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
A = [{"name": "x.a", "arguments": {}}]
B = [{"name": "x.b", "arguments": {}}]


def _run(path: Path, scores: dict, calls: dict, votes: dict | None = None):
    (path / "logs").mkdir(parents=True)
    (path / "scores.jsonl").write_text("".join(json.dumps({"id": i, "score": s, "category": "ok" if s == 1 else
                                                           "wrong_tool"}) + "\n" for i, s in scores.items()))
    (path / "submission.jsonl").write_text("".join(json.dumps({"id": i, "tool_calls": calls[i]}) + "\n"
                                                   for i in scores))
    for i in scores:
        steps = [{"vote": v} for v in (votes or {}).get(i, [])]
        (path / "logs" / f"{i}.json").write_text(json.dumps({"id": i, "trace": {"steps": steps, "seconds": 1.0}}))


def _rollouts(path: Path, rows: list[tuple]):
    path.write_text("".join(json.dumps({"id": i, "rollout": k, "score": {"score": s}, "calls": c, "measure": True})
                            + "\n" for i, k, s, c in rows))


def test_ceiling_majority_and_unanimous(tmp_path):
    # s1: greedy wrong (A), 3 of 4 samples right (B): fixable, best is the majority
    # s2: greedy wrong (A), 1 of 4 right (B): fixable by a minority answer only
    # s3: greedy wrong, every answer the same: unanimous
    # s4: greedy right
    _run(tmp_path / "base", {"s1": 0.0, "s2": 0.0, "s3": 0.0, "s4": 1.0}, {"s1": A, "s2": A, "s3": A, "s4": B})
    rows = [("s1", k, 1.0 if k else 0.0, B if k else A) for k in range(4)]
    rows += [("s2", k, 1.0 if k == 0 else 0.0, B if k == 0 else A) for k in range(4)]
    rows += [("s3", k, 0.0, A) for k in range(4)] + [("s4", k, 1.0, B) for k in range(4)]
    _rollouts(tmp_path / "roll.jsonl", rows)
    _run(tmp_path / "vote", {"s1": 1.0, "s2": 0.0, "s3": 0.0, "s4": 1.0}, {"s1": B, "s2": A, "s3": A, "s4": B},
         votes={"s1": [{"distinct": 2, "chosen": 1}], "s4": [{"distinct": 1, "chosen": 0}]})
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "eval/ceiling.py"), "--set", "dev", str(tmp_path / "base"),
                        str(tmp_path / "vote"), str(tmp_path / "roll.jsonl"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = json.loads((out / "summary.json").read_text())["dev"]
    assert s["k"] == 4 and s["greedy"] == 0.25 and s["ceiling"] == 0.75
    assert s["fixable"] == 2 and s["fixable_by_majority"] == 1 and s["unanimous_wrong"] == 1
    assert s["gain_if_majority_fixed"] == pytest.approx(0.25)
    v = s["vote"]
    assert v["delta"] == pytest.approx(0.25) and v["better"] == 1 and v["split_steps"] == 1 and v["overridden"] == 1


def test_measurement_rows_are_refused_as_training_data(tmp_path):
    _rollouts(tmp_path / "roll.jsonl", [("s1", 0, 1.0, A)])
    r = subprocess.run([sys.executable, str(ROOT / "scripts/build_preferences.py"), "--data", str(tmp_path),
                        "--gold", str(tmp_path / "roll.jsonl"), "--rollouts", str(tmp_path / "roll.jsonl"),
                        "--out", str(tmp_path / "pref")], capture_output=True, text=True)
    assert r.returncode != 0 and "never training data" in r.stderr
    assert not (tmp_path / "pref").exists()
