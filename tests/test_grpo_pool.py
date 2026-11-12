"""Round-26 GRPO pool at real proportions (scripts/grpo_pool.py): groups, families, quotas and caps."""
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import grpo_pool as G

from lifemate.io.dataset import Split

ASK = "sys.ask_missing_info"
CATALOG = {"apps": [
    {"id": "alarm", "group": "planning", "tools": [{"name": "alarm.create"}, {"name": "alarm.list"}]},
    {"id": "parking", "group": "mobility", "tools": [{"name": "parking.find"}, {"name": "parking.reserve"}]},
    {"id": "sms", "group": "communication", "tools": ["sms.send"]},
]}
GROUPS = G.group_map(CATALOG)


def call(name):
    return {"name": name, "arguments": {}}


def test_group_family_and_ask_follow_the_gold():
    calls = [call("parking.find"), call("sms.send"), call(ASK)]
    assert G.group_of(calls, GROUPS) == "mobility"          # the first app the request uses
    assert G.group_of([call(ASK)], GROUPS) == G.ASK_ONLY
    assert G.group_of([call("tv.on")], GROUPS) == "tv"         # no catalog entry: the app id
    assert G.family_of(calls) == "parking.find>sms.send>" + ASK
    assert G.ends_in_ask(calls) and not G.ends_in_ask(calls[:2])


def test_targets_are_the_mean_of_the_real_and_public_shares():
    real = [[call("alarm.create")]] * 3 + [[call(ASK)]]
    public = [[call("parking.find")]] * 2 + [[call("alarm.list")]] * 2
    r, r_ask = G.shares(real, GROUPS)
    p, _ = G.shares(public, GROUPS)
    assert r == {"ask_only": 0.25, "planning": 0.75} and r_ask == 0.25
    t = G.blend(r, p, 0.5)
    assert abs(t["planning"] - 0.625) < 1e-9 and abs(t["mobility"] - 0.25) < 1e-9 and abs(sum(t.values()) - 1) < 1e-9


def cand(i, group, family=None, source=None, mean=0.5, ask=False, split="s"):
    return {"split": split, "id": f"{group}{i}", "source": source or f"{group}{i}", "group": group,
            "family": family or f"{group}-f{i % 50}", "mean": mean, "ask": ask, "mixed": True}


def test_draw_keeps_the_target_shares_and_hands_on_a_shortfall():
    cands = [cand(i, "a") for i in range(400)] + [cand(i, "b") for i in range(400)] + [cand(i, "c") for i in range(10)]
    pool = G.draw(cands, {"a": 0.5, "b": 0.3, "c": 0.2}, 200, family_cap=1.0, source_cap=9, ask_share=None, max_over=None)
    n = Counter(c["group"] for c in pool)
    assert len(pool) == 200 and n["c"] == 10                     # c has only 10: its other 30 places go to a and b
    assert abs(n["a"] / (n["a"] + n["b"]) - 0.5 / 0.8) < 0.02
    # with a limit of 1.1x the target, a and b cannot take all of c's places
    pool = G.draw(cands, {"a": 0.5, "b": 0.3, "c": 0.2}, 200, family_cap=1.0, source_cap=9, ask_share=None, max_over=1.1)
    n = Counter(c["group"] for c in pool)
    assert n["a"] <= 110 and n["b"] <= 66 and len(pool) < 200
    fitted = G.draw_fitted(cands, {"a": 0.5, "b": 0.3, "c": 0.2}, 200, 1.0, 9, None, max_over=1.1)
    m = Counter(c["group"] for c in fitted)
    assert all(m[g] <= math.ceil(1.1 * t * len(fitted) - 1e-9) for g, t in (("a", 0.5), ("b", 0.3), ("c", 0.2)))


def test_draw_caps_families_sources_and_asks_and_prefers_half_right():
    cands = ([cand(i, "a", family="same", mean=0.5) for i in range(30)]
             + [cand(i, "a", family=f"f{i}", source="one", mean=0.5) for i in range(30, 60)]
             + [cand(i, "a", family=f"g{i}", ask=True) for i in range(60, 90)]
             + [cand(i, "a", family=f"h{i}", mean=0.75 if i % 2 else 0.25) for i in range(90, 200)])
    pool = G.draw(cands, {"a": 1.0}, 100, family_cap=0.05, source_cap=2, ask_share=0.1, max_over=None)
    assert len(pool) == 100
    assert sum(c["family"] == "same" for c in pool) == 5
    assert sum(c["source"] == "one" for c in pool) == 2
    assert sum(c["ask"] for c in pool) == 10
    near_half = [c for c in pool if c["mean"] == 0.5 and not c["ask"]]
    assert len(near_half) == 7                                       # all the capped half-right ones come first


def test_a_swapped_copy_takes_its_source_gold(tmp_path):
    base = Split(split_dir=tmp_path, name="train", samples=[
        {"id": "t1", "label": {"tool_calls": [call("parking.find")]}}])
    copy = Split(split_dir=tmp_path, name="copies", samples=[
        {"id": "v1", "source_id": "t1", "label": {"tool_calls": [call("xq_find")]}}])   # renamed tools
    real = Split(split_dir=tmp_path, name="real", samples=[{"id": "r1", "label": {"tool_calls": [call("alarm.create")]}}])
    rows = ([{"id": "v1", "split": "copies", "source_id": "t1", "score": {"score": s}, "measure": True} for s in (1, 0)]
            + [{"id": "r1", "split": "real", "source_id": "r1", "score": {"score": s}, "measure": True} for s in (1, 1)])
    groups = {"train": GROUPS, "copies": {}, "real": GROUPS}
    out = {c["id"]: c for c in G.candidates(rows, {"copies": copy, "real": real}, base, groups, {"parking.find"})}
    assert out["v1"]["group"] == "mobility" and out["v1"]["family"] == "parking.find" and out["v1"]["mixed"]
    assert out["r1"]["group"] == "planning" and not out["r1"]["mixed"] and out["r1"]["mean"] == 1.0
    assert not out["v1"]["new_app"] and out["r1"]["new_app"]   # alarm.create is not in the known (train) tools


def test_two_parts_keep_the_new_app_share_when_one_part_is_short():
    old = [cand(i, "a") for i in range(30)]
    new = [cand(i, "b", split="n") for i in range(300)]
    pools = G.draw_parts([(0.6, old, {"a": 1.0}, None), (0.4, new, {"b": 1.0}, None)], 200, 1.0, 9, max_over=None)
    assert len(pools[0]) == 30 and len(pools[1]) == 20      # 30 old requests are 60% of a pool of 50


def test_floor_gives_a_group_the_targets_lack_the_smallest_share():
    t = G.with_floor({"a": 0.6, "b": 0.3, "c": 0.1, "d": 0.0}, {"a", "e"})
    assert set(t) == {"a", "b", "c", "e"} and abs(t["e"] - t["c"]) < 1e-9 and abs(sum(t.values()) - 1) < 1e-9
