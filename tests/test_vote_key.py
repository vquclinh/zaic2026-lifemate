"""The vote key of agent/select.py: the whole call (tool and every argument). Invented data."""
import json

from lifemate.agent.select import action_key, select
from lifemate.llm.base import Candidate


def _sms(contact, content):
    return json.dumps({"name": "sms.send", "arguments": {"contact_id": contact, "content": content}}, ensure_ascii=False)


STOP = json.dumps({"name": "stop", "arguments": {}})
A, B, C = (_sms("lh_7", "Tối nay con về trễ nha mẹ"), _sms("lh_7", "Tối nay con về trễ nha"),
           _sms("lh_7", "Mẹ ơi con sẽ về muộn"))


def test_exact_key_counts_each_wording_apart():
    cands = [Candidate(STOP), Candidate(A), Candidate(B), Candidate(C), Candidate(STOP)]
    chosen, info = select(cands, key=action_key)
    assert chosen.text == STOP and info["votes"] == 2 and info["distinct"] == 4


def test_key_ignores_spacing_and_argument_order():
    a = json.dumps({"name": "sms.send", "arguments": {"contact_id": "lh_7", "content": "x"}})
    b = '{"name":"sms.send","arguments":{"content":"x","contact_id":"lh_7"}}'
    assert action_key(a) == action_key(b) is not None
    assert action_key("not json") is None
