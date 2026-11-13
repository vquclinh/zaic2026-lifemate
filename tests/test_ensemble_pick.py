"""eval/ensemble_pick.py: members chosen from finished runs by a simulated vote. Invented data."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from ensemble_pick import main, pick, same_answer, simulate, vote  # noqa: E402

FUZZY = lambda name: {"content"} if name == "sms.send" else set()  # noqa: E731


def _ans(*calls, h="h1"):
    return {"tool_calls": [{"name": n, "arguments": a} for n, a in calls], "state_hash": h}


SEND = lambda text, h="h1": _ans(("sms.send", {"contact_id": "lh_1", "content": text}), h=h)  # noqa: E731


def test_same_answer_uses_the_competition_matching():
    assert same_answer(SEND("con về trễ nha mẹ"), SEND("con về trễ nha"), FUZZY)       # wording within token-F1
    assert not same_answer(SEND("con về trễ nha mẹ"), SEND("mai họp lúc tám giờ"), FUZZY)
    assert not same_answer(SEND("a b c"), SEND("a b c", h="h2"), FUZZY)                  # another final state
    assert not same_answer(SEND("a b c"), _ans(h="h1"), FUZZY)


def test_vote_majority_and_ties_keep_the_base():
    a, b, c = SEND("x y z"), _ans(("alarm.create", {"time": "06:30"}), h="h2"), _ans(h="h3")
    assert vote([a, b, b], FUZZY) == 1          # two against the base
    assert vote([a, b, c], FUZZY) == 0          # all differ: the base
    assert vote([a, a, b], FUZZY) == 0
    assert vote([a, b, b, a, c], FUZZY) == 0    # 2 against 2: the base's group


def _scores(pattern):
    return {f"q_{600 + i:04d}": float(v) for i, v in enumerate(pattern)}


def test_pick_keeps_close_members_that_fix_the_base():
    ids = sorted(_scores([0] * 6))
    right, wrong = SEND("a b c"), _ans(h="bad")
    # base: wrong on the first two requests. good1 and good2 fix one each and both fix the first; weak is far below.
    ans = {"base": {i: (wrong if k < 2 else right) for k, i in enumerate(ids)},
           "good1": {i: (wrong if k == 1 else right) for k, i in enumerate(ids)},
           "good2": {i: right for i in ids},
           "weak": {i: (right if k < 2 else _ans(h=f"w{k}")) for k, i in enumerate(ids)}}
    score = {"base": _scores([0, 0, 1, 1, 1, 1]), "good1": _scores([1, 0, 1, 1, 1, 1]),
             "good2": _scores([1, 1, 1, 1, 1, 1]), "weak": _scores([1, 1, 0, 0, 0, 0])}
    res = pick("base", ["good1", "good2", "weak"], ans, score, FUZZY, size=3, close=20.0)
    assert res["eligible"] == ["good1", "good2"] and not res["solo"]["weak"]["close"]
    assert res["kept"] == ["base", "good1", "good2"]
    g = res["groups"][0]
    assert g["overrides"] == 1 and g["better"] == 1 and g["worse"] == 0   # only the first request has two against one
    assert abs(g["gain"] - 100 / 6) < 1e-6 and abs(g["oracle"] - 100.0) < 1e-6
    # the weak member would be allowed with a wide margin; the parameter limit can leave a group out
    res = pick("base", ["good1", "good2", "weak"], ans, score, FUZZY, size=3, close=100.0,
               params={"good1": 5, "good2": 5, "weak": 1}, budget=6)
    assert ["base", "good1", "good2"] in res["over_budget"] and len(res["groups"]) == 2
    assert simulate(["base", "good2", "weak"], ans, score, FUZZY)["overrides"] == 2


def test_cli_pools_runs(tmp_path):
    cat = {"apps": [{"id": "sms", "name_vi": "Tin nhắn", "tools": [{
        "name": "sms.send", "kind": "write", "description": "", "returns": "",
        "parameters": {"type": "object", "required": ["contact_id", "content"], "properties": {
            "contact_id": {"type": "string"}, "content": {"type": "string", "x-match": "fuzzy"}}}}]}]}
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "train_tools_catalog.json").write_text(json.dumps(cat))

    def run(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "submission.jsonl").write_text("".join(json.dumps({"id": i, **a}) + "\n" for i, a, _ in rows))
        (d / "scores.jsonl").write_text("".join(json.dumps({"id": i, "score": s}) + "\n" for i, _, s in rows))
        return str(d)

    good, bad = SEND("a b c"), _ans(h="bad")
    base = run("base", [("q_0601", bad, 0.0), ("q_0602", good, 1.0)])
    m1 = run("m1", [("q_0601", good, 1.0), ("q_0602", good, 1.0)])
    m2a, m2b = run("m2a", [("q_0601", SEND("a b c d"), 1.0)]), run("m2b", [("q_0602", good, 1.0)])
    out = tmp_path / "pick.json"
    main(["--data", str(tmp_path / "d"), "--base", f"base={base}", "--cand", f"m1={m1}", "--cand", f"m2={m2a}+{m2b}",
          "--out", str(out), "--report", str(tmp_path / "pick.md")])
    res = json.loads(out.read_text())
    assert res["kept"] == ["base", "m1", "m2"] and res["groups"][0]["better"] == 1
    assert "**kept**" in (tmp_path / "pick.md").read_text()
