"""Round 5: kinds of DPO pairs, the plan alignment, the per-sample cap and the gate of scripts/dpo_pairs.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from lifemate.agent.actions import STOP
from lifemate.agent.plan import parse_plan, plan_text
from lifemate.io.catalog import ASK_TOOL
from lifemate.prompt.builder import action_text
from lifemate.training.preferences import (DECISION_KINDS, PAIR_KINDS, align_plan_request, pair_kind,
                                           select_pairs)

ROOT = Path(__file__).resolve().parents[1]
SEARCH = action_text("contacts.search", {"query": "mẹ"})
SEND = action_text("sms.send", {"contact_id": "c_01", "content": "con về muộn"})
SEND_OTHER = action_text("sms.send", {"contact_id": "c_02", "content": "con về muộn"})
ASK = action_text(ASK_TOOL, {"missing_params": ["time"]})
END = action_text(STOP, {})
HEAD = [{"role": "system", "content": "sys"}, {"role": "user", "content": "nhắn mẹ là con về muộn"}]


def _plan(request, mode, calls):
    return plan_text(request, mode, calls)


def test_action_kinds():
    assert pair_kind(ASK, SEND) == "should_ask"
    assert pair_kind(ASK, END) == "should_ask"
    assert pair_kind(SEND, ASK) == "should_not_ask"
    assert pair_kind(END, ASK) == "should_not_ask"
    assert pair_kind(END, SEND) == "should_stop"
    assert pair_kind(SEND, END) == "stopped_early"
    assert pair_kind(SEARCH, SEND) == "wrong_tool"
    assert pair_kind(SEND, SEND_OTHER) == "wrong_args"
    assert pair_kind(SEND, "gửi tin nhắn đi") == "invalid"
    assert pair_kind(SEND, _plan("x", "act", ["sms.send"])) == "invalid"


def test_plan_kinds():
    gold_act = _plan("nhắn mẹ là con về muộn", "act", ["contacts.search", "sms.send"])
    assert pair_kind(_plan("r", "ask", [ASK_TOOL]), _plan("r", "act", ["sms.send"])) == "plan_should_ask"
    assert pair_kind(gold_act, _plan("r", "ask", [ASK_TOOL])) == "plan_should_not_ask"
    assert pair_kind(gold_act, _plan("r", "none", [])) == "plan_mode"
    assert pair_kind(gold_act, _plan("r", "act", ["sms.send"])) == "plan_calls"
    assert pair_kind(gold_act, SEND) == "invalid"
    assert set(DECISION_KINDS) < set(PAIR_KINDS)


def test_plan_alignment_keeps_only_the_decision():
    gold = _plan("nhắn mẹ là con về muộn", "act", ["contacts.search", "sms.send"])
    rollout = _plan("nhắn mẹ là con về mượn", "none", [])
    aligned = align_plan_request(gold, rollout)
    assert parse_plan(aligned) == {"request": "nhắn mẹ là con về muộn", "mode": "none", "calls": []}
    # the request comes first, so both sequences share every token up to the mode
    assert aligned.split('"mode"')[0] == gold.split('"mode"')[0]
    assert align_plan_request(SEND, END) == END  # actions are left as they are


def _pair(sid, chosen, rejected, n_context=2):
    return {"id": sid, "transcripts": "asr", "messages": HEAD[:n_context], "chosen": chosen, "rejected": rejected,
            "rollout_score": 0.0}


def test_select_pairs_caps_each_sample_and_keeps_decisions_first():
    gold = _plan("nhắn mẹ là con về muộn", "act", ["contacts.search", "sms.send"])
    rows = [_pair("a", SEND, SEND_OTHER), _pair("a", SEARCH, SEND), _pair("a", END, SEND),
            _pair("a", SEND, END),
            # two plan pairs that differ only in the rollout's request: one pair after the alignment
            _pair("b", gold, _plan("nhắn mẹ con về mượn", "none", [])),
            _pair("b", gold, _plan("nhắn mẹ là con về muộn à", "none", []))]
    kept, dropped = select_pairs(rows, max_per_sample=2)
    kinds_a = [r["kind"] for r in kept if r["id"] == "a"]
    assert kinds_a == ["should_stop", "stopped_early"]
    assert [r["kind"] for r in kept if r["id"] == "b"] == ["plan_mode"]
    assert dropped == {"duplicate": 1, "same_after_alignment": 0, "over_cap": 2}
    assert all(r["rejected"] != r["chosen"] for r in kept)


def test_cli_writes_pairs_report_and_gate(tmp_path):
    pref = tmp_path / "pref" / "dpo_hard"
    pref.mkdir(parents=True)
    rows = [_pair(f"s{i}", ASK, SEND) for i in range(3)] + [_pair("s9", SEND, SEND_OTHER)]
    (pref / "dpo.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (pref / "stats.json").write_text(json.dumps({"groups": 10, "perfect": 30, "imperfect": 10, "pairs": 4,
                                                 "left_good_contexts": 2}))
    out = tmp_path / "pairs"

    def run(min_pairs, min_decision):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/dpo_pairs.py"), "--pref", str(pref), "--out", str(out),
                            "--min-pairs", str(min_pairs), "--min-decision", str(min_decision)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads((out / "stats.json").read_text())

    stats = run(4, 3)
    assert stats["pairs"] == 4 and stats["decision_pairs"] == 3 and stats["passed"]
    assert stats["kinds"] == {"should_ask": 3, "wrong_args": 1}
    assert len((out / "pairs.jsonl").read_text().splitlines()) == 4
    assert "PASSED" in (out / "report.md").read_text()
    assert not run(4, 4)["passed"] and not run(5, 3)["passed"]
