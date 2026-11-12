"""Round-25 pseudo labels (scripts/pseudo_labels.py): agreement of answers, the gate and the selection."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pseudo_labels as P

FUZZY = {"notes.create": {"content"}, "calendar.create_event": {"title"}}


def fuzzy_of(name):
    return FUZZY.get(name, set())


def call(name, **args):
    return {"name": name, "arguments": args}


def answer(*calls, h="h1"):
    return {"calls": list(calls), "state_hash": h}


ORDER = call("alarm.create", time="2030-01-02T07:00:00+07:00")
NOTE = call("notes.create", title="Mua sắm", content="nhớ mua thêm giấy in màu")
NOTE_REWORDED = call("notes.create", title="Mua sắm", content="nhớ mua thêm giấy in")


def test_agreement_follows_the_metric():
    assert P.agree(answer(ORDER), answer(ORDER), fuzzy_of)
    assert not P.agree(answer(call("alarm.create", time="2030-01-02T07:30:00+07:00")), answer(ORDER), fuzzy_of)
    assert P.agree(answer(NOTE_REWORDED), answer(NOTE), fuzzy_of)        # free text at token F1 > 0.6
    assert not P.agree(answer(ORDER, h="h2"), answer(ORDER, h="h1"), fuzzy_of)  # another final state
    assert not P.agree(answer(ORDER, NOTE), answer(ORDER), fuzzy_of)     # one call more


def test_choose_takes_the_answer_most_others_agree_with():
    answers = [answer(ORDER, h="a"), answer(NOTE), answer(NOTE_REWORDED), answer(NOTE)]
    i, votes = P.choose(answers, fuzzy_of)
    assert i == 1 and votes == 3


def rollouts(sid, answers, scores):
    return [{"id": sid, "rollout": k, "calls": a["calls"], "state_hash": a["state_hash"], "score": {"score": s},
             "measure": True} for k, (a, s) in enumerate(zip(answers, scores))]


def test_requests_votes_greedy_and_group():
    rows = (rollouts("x1", [answer(ORDER)] * 3 + [answer(NOTE)], [1, 1, 1, 0])
            + rollouts("x2", [answer(call("pantry.list_items"), h="p")] * 4, [1] * 4)
            + rollouts("x3", [answer(ORDER), answer(NOTE), answer(ORDER, h="z"), answer(NOTE, h="w")], [1, 0, 0, 0]))
    greedy = {"x1": answer(ORDER), "x2": answer(call("pantry.list_items"), h="q")}
    reqs = {r["id"]: r for r in P.requests(rows, greedy, fuzzy_of)}
    assert reqs["x1"]["votes"] == 3 and reqs["x1"]["greedy_agrees"] and reqs["x1"]["group"] == "train_apps"
    assert reqs["x2"]["group"] == "public_apps" and not reqs["x2"]["greedy_agrees"]  # greedy reached another state
    assert reqs["x3"]["votes"] == 1 and not reqs["x3"]["greedy_agrees"]               # no greedy answer for x3
    assert P.passes(reqs["x1"], 0.75) and not P.passes(reqs["x1"], 1.0) and not P.passes(reqs["x2"], 0.5)


def test_gate_picks_the_filter_that_keeps_most_and_reaches_the_precision():
    good = [{"id": f"g{i}", "votes": 8, "k": 8, "greedy_agrees": True, "group": "train_apps", "ask": False, "score": 1.0}
            for i in range(40)]
    split = [{"id": f"s{i}", "votes": 6, "k": 8, "greedy_agrees": True, "group": "train_apps", "ask": False,
              "score": 1.0 if i % 4 else 0.0} for i in range(40)]
    asks = [{"id": f"a{i}", "votes": 8, "k": 8, "greedy_agrees": True, "group": "train_apps", "ask": True, "score": 0.0}
            for i in range(3)]
    lines, choice = P.gate_table({"dev": good + split + asks, "unseen": good}, precision=0.9, min_kept=20)
    # all-agree with asks: 40/43 = 93% passes; adding the 6-of-8 ones drops to 70/83 = 84%
    assert choice["train_apps"] == {"share": 1.0, "no_ask": False}
    assert choice["public_apps"] is None
    assert any("| dev | train_apps | 83 | 0.750 | kept | 83 |" in line for line in lines)
    _, strict = P.gate_table({"dev": good + split + asks}, precision=0.99, min_kept=20)
    assert strict["train_apps"] == {"share": 1.0, "no_ask": True}   # only leaving the asks out reaches 99%


def test_one_filter_is_chosen_on_all_rows_and_holds_for_both_groups():
    row = lambda i, votes, group, score: {"id": f"{group}{i}", "votes": votes, "k": 8, "greedy_agrees": True,
                                          "group": group, "ask": False, "score": score}
    dev = [row(i, 8, "train_apps", 1.0) for i in range(30)] + [row(i, 6, "train_apps", 1.0 if i % 5 else 0.0) for i in range(30)]
    unseen = [row(i, 8, "train_apps", 1.0) for i in range(25)]
    lines, choice = P.gate_table({"dev": dev, "unseen": unseen}, precision=0.9, min_kept=20, one_filter=True)
    # 6 of 8: dev 54/60 = 90% passes; no public-app row was needed for the public-app group to get the filter
    assert choice["train_apps"] == choice["public_apps"] == {"share": 0.75, "no_ask": True}
    assert any("| dev | all | 60 | 0.750 |" in line for line in lines)
    _, apart = P.gate_table({"dev": dev, "unseen": unseen}, precision=0.9, min_kept=20)
    assert apart["public_apps"] is None                                  # without it the group has no labelled rows


def test_wilson_low_is_below_the_rate():
    assert 0.0 < P.wilson_low(95, 100) < 0.95
    assert P.wilson_low(0, 0) == 0.0


def test_select_writes_the_chosen_trajectory_and_refuses_measurement_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "fuzzy_for", lambda data: fuzzy_of)
    conv = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    rows = []
    for k in range(4):
        a = answer(ORDER) if k else answer(NOTE)
        rows.append({"id": "p1", "rollout": k, "calls": a["calls"], "state_hash": a["state_hash"], "messages": conv,
                     "targets": [2], "complete": True, "score": None})
    roll = tmp_path / "roll.jsonl"
    roll.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    greedy = tmp_path / "greedy.jsonl"
    greedy.write_text(json.dumps({"id": "p1", "tool_calls": [ORDER], "state_hash": "h1"}) + "\n")
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"k": 4, "share": {"train_apps": {"share": 0.75, "no_ask": True}, "public_apps": None}}))
    dev = tmp_path / "dev.txt"
    dev.write_text("train_9999\n")
    out = tmp_path / "pseudo.jsonl"
    sys.argv = ["x", "select", "--data", "d", "--rollouts", str(roll), "--greedy", str(greedy), "--choice", str(choice),
                "--dev-ids", str(dev), "--out", str(out)]
    P.main()
    kept = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(kept) == 1 and kept[0]["rollout"] == 1 and kept[0]["source"] == "pseudo" and kept[0]["votes"] == 3
    roll.write_text(json.dumps({**rows[0], "measure": True, "messages": None}) + "\n")
    with pytest.raises(AssertionError):
        P.main()
