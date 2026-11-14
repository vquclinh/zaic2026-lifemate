"""eval/route_check.py: routes chosen on one half are scored on the other. Invented ids and scores."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import route_check as R  # noqa: E402


def test_features_from_the_sample_and_the_planner():
    sample = {"context": {"current_time": "2026-10-06T09:00:00+07:00", "installed_apps": {"calendar": {}}},
              "history": [{"role": "user"}, {"role": "assistant"}, {"role": "user"}]}
    log = {"transcripts": {"final_nbest": ["mai nhắc tôi gọi cho chị Hoa"]},
           "trace": {"plan": {"plan": {"mode": "act", "calls": ["contacts.search", "sms.send", "contacts.get"]}}}}
    f = R.features(sample, log)
    assert f == {"batch": "seq", "history": "1-2", "words": "<=12", "mode": "act", "apps": "2", "first_app": "contacts"}
    assert R.features({}, {})["first_app"] == "none"


def _setup():
    ids = [f"x_{i}" for i in range(40)]
    feats = {i: {"mode": "ask" if n % 2 else "act"} for n, i in enumerate(ids)}
    base = {i: (0.0 if feats[i]["mode"] == "ask" else 1.0) for i in ids}
    other = {i: 1.0 for i in ids}            # better on every "ask" request
    worse = {i: 0.0 for i in ids}
    return ids, feats, {"base": base, "other": other, "worse": worse}


def test_a_clear_kind_is_routed_and_checked_on_the_other_half():
    ids, feats, runs = _setup()
    halves = [ids[:20], ids[20:]]
    r = R.cross_check(halves, feats, runs, "base", "mode", margin=3, min_n=5)
    assert r["chosen"] == [{"ask": "other"}, {"ask": "other"}]
    assert r["gain"] == 50.0 and r["better"] == 20 and r["worse"] == 0 and r["routed"] == 20


def test_no_route_below_the_margin_or_the_size():
    ids, feats, runs = _setup()
    assert R.choose(ids[:20], feats, runs, "base", "mode", margin=101, min_n=5) == {}
    assert R.choose(ids[:20], feats, runs, "base", "mode", margin=3, min_n=11) == {}
