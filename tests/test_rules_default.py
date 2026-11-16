"""The rule families are on by default (config.py, DEFAULT_RULES) and can be switched off."""
from lifemate.agent.rules import RULE_NAMES
from lifemate.config import DEFAULT_RULES, load_config


def test_rules_on_by_default_and_can_be_switched_off():
    assert tuple(DEFAULT_RULES) == tuple(RULE_NAMES)
    assert load_config(None).agent.rules == list(RULE_NAMES)
    assert load_config(None, ["agent.rules=[]"]).agent.rules == []
    assert load_config(None, ["agent.rules=[produce]"]).agent.rules == ["produce"]
