"""Round 29: the match vote key (free-text arguments do not split the vote) and the medoid wording. Invented data."""
import json

from lifemate.agent.select import action_key, match_key, select, text_medoid
from lifemate.io.catalog import Catalog
from lifemate.llm.base import Candidate

CAT = Catalog({"apps": [
    {"id": "sms", "name_vi": "Tin nhắn", "tools": [
        {"name": "sms.send", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "required": ["contact_id", "content"],
                        "properties": {"contact_id": {"type": "string", "x-ref": "contact"},
                                       "content": {"type": "string", "x-match": "fuzzy"}}}}]},
    {"id": "alarm", "name_vi": "Báo thức", "tools": [
        {"name": "alarm.create", "kind": "write", "description": "", "returns": "",
         "parameters": {"type": "object", "required": ["time"], "properties": {"time": {"type": "string"}}}}]}]})


def _sms(contact, content):
    return json.dumps({"name": "sms.send", "arguments": {"contact_id": contact, "content": content}}, ensure_ascii=False)


STOP = json.dumps({"name": "stop", "arguments": {}})
A, B, C = (_sms("lh_7", "Tối nay con về trễ nha mẹ"), _sms("lh_7", "Tối nay con về trễ nha"),
           _sms("lh_7", "Mẹ ơi con sẽ về muộn"))


def test_exact_key_splits_on_wording_and_match_key_does_not():
    cands = [Candidate(STOP), Candidate(A), Candidate(B), Candidate(C), Candidate(STOP)]
    chosen, info = select(cands, key=action_key)
    assert chosen.text == STOP and info["votes"] == 2 and info["distinct"] == 4   # the flaw: 3 of 5 want to send
    chosen, info = select(cands, key=match_key(CAT), pick=text_medoid(CAT))
    assert info["votes"] == 3 and info["distinct"] == 2
    assert chosen.text == A   # the wording closest to the other two (A and B share most words); earliest on a tie


def test_match_key_keeps_exact_arguments_apart():
    key = match_key(CAT)
    assert key(A) == key(C) and key(A) != key(_sms("lh_8", "Tối nay con về trễ nha mẹ"))
    t1 = json.dumps({"name": "alarm.create", "arguments": {"time": "06:30"}})
    t2 = json.dumps({"name": "alarm.create", "arguments": {"time": "07:30"}})
    assert key(t1) != key(t2) and key(STOP) == "stop" and key("not json") is None
    # a tool the catalog does not know (the ask tool) is voted on as it is
    ask = json.dumps({"name": "sys.ask_missing_info", "arguments": {"tool_name": "sms.send", "params": ["content"]}})
    assert key(ask) == action_key(ask)
    # an empty text is not the same action as a filled one
    assert key(_sms("lh_7", "")) != key(A)


def test_greedy_wins_ties_and_small_groups():
    pick = text_medoid(CAT)
    chosen, info = select([Candidate(C), Candidate(A)], key=match_key(CAT), pick=pick)
    assert chosen.text == C and info["votes"] == 2   # two wordings cannot outvote each other: the first (greedy)
    chosen, _ = select([Candidate(C), Candidate(STOP), Candidate(STOP), Candidate(A)], key=match_key(CAT), pick=pick)
    assert chosen.text == C   # 2 against 2: the key that appears first
    # three identical wordings and a different one: an identical one
    chosen, _ = select([Candidate(C), Candidate(A), Candidate(A), Candidate(A)], key=match_key(CAT), pick=pick)
    assert chosen.text == A


def test_guard_filter_still_applies_with_the_match_key():
    class Verdict:
        def __init__(self, ok): self.ok, self.soft = ok, False

    class Guard:
        def peek(self, call): return Verdict(call["arguments"].get("contact_id") != "lh_bad")

    bad = _sms("lh_bad", "x")
    chosen, info = select([Candidate(bad), Candidate(bad), Candidate(A)], Guard(), key=match_key(CAT), pick=text_medoid(CAT))
    assert chosen.text == A and info["filtered"] == 2
