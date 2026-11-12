"""Round 28: the two halves of dev + unseen, the switch that lets one half into GRPO, and the half's pool."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import half_pool
import real_halves

from lifemate.training.grpo import allowed_ids, real_half_ids

SPLITS = ROOT / "eval/splits"


def _rows(n):
    return [{"id": f"x_{i:04d}", "set": "dev" if i % 3 else "unseen", "tier": "hard" if i % 4 else "easy",
             "ask": i % 7 == 0, "group": f"g{i % 5}"} for i in range(n)]


def test_deal_is_a_balanced_partition():
    rows = _rows(301)
    a, b = real_halves.deal(rows, 1)
    assert not set(a) & set(b) and len(a) + len(b) == 301 and abs(len(a) - len(b)) <= 1
    da, db = real_halves.describe(rows, a), real_halves.describe(rows, b)
    for key in ("dev", "unseen", "hard", "easy", "ask"):
        assert abs(da[key] - db[key]) <= len(real_halves.strata(rows))   # at most one request apart per stratum
    assert real_halves.deal(rows, 1) == (a, b) and real_halves.deal(rows, 2) != (a, b)


def test_the_committed_halves_cut_dev_and_unseen_in_two():
    a, b = real_half_ids("a", SPLITS), real_half_ids("b", SPLITS)
    every = real_half_ids("all", SPLITS)
    assert not a & b and a | b == every and len(a) == len(b) == 187
    assert not every & set(real_halves.read_ids(SPLITS / "train_fit_seen.txt"))
    assert real_half_ids(None, SPLITS) == set()


def test_a_half_gets_into_training_only_with_its_switch():
    half_a = str(SPLITS / "real_half_a.txt")
    with pytest.raises(SystemExit):
        allowed_ids([half_a], SPLITS)
    with pytest.raises(SystemExit):
        allowed_ids([half_a], SPLITS, "b")
    assert allowed_ids([half_a], SPLITS, "a") == real_half_ids("a", SPLITS)
    assert allowed_ids([half_a, str(SPLITS / "real_half_b.txt")], SPLITS, "all") == real_half_ids("all", SPLITS)
    with pytest.raises(SystemExit):
        real_half_ids("c", SPLITS)


def _gate(sid, scores, split="train", source=None):
    return [{"id": sid, "split": split, "source_id": source, "score": {"score": s}, "measure": True} for s in scores]


def test_pool_takes_mixed_real_requests_and_capped_copies():
    rows = (_gate("q_0601", [1, 0, 1, 1]) + _gate("q_0102", [1, 1, 1, 1]) + _gate("q_0703", [0, 0, 0, 0])
            + _gate("c1", [1, 0, 0, 1], "w1", "q_0102") + _gate("c2", [1, 1, 1, 0], "w1", "q_0102")
            + _gate("c3", [0, 1, 1, 0], "w2", "q_0102") + _gate("c4", [1, 1, 1, 1], "w2", "q_0601"))
    cands = half_pool.gated(rows)
    pool = half_pool.select(cands, 2)
    assert {c["id"] for c in pool} == {"q_0601", "c1", "c3"}          # c2 is the third mixed copy of r2, furthest from half
    assert {c["id"] for c in half_pool.select(cands, 0)} == {"q_0601"}
    text = "\n".join(half_pool.report("a", cands, pool, {"q_0601"}))
    assert "3 requests (1 real, 2 copies)" in text and "| real | 3 | 4 |" in text
    assert "at least one of the answers fully right 66.7%" in text
