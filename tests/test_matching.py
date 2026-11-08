from lifemate.scoring.matching import calls_match, match_calls, token_f1


def test_token_f1_normalises_case_and_unicode():
    assert token_f1("Mai Họp", "mai họp") == 1.0
    assert token_f1("é", "é") == 1.0


def test_fuzzy_threshold():
    gold = {"name": "sms.send", "arguments": {"content": "mai họp lúc ba giờ nhé"}}
    close = {"name": "sms.send", "arguments": {"content": "mai họp lúc ba giờ"}}
    far = {"name": "sms.send", "arguments": {"content": "hủy họp"}}
    assert calls_match(close, gold, {"content"})
    assert not calls_match(far, gold, {"content"})
    assert not calls_match(close, gold, set())  # not fuzzy: exact


def test_empty_values_count_as_absent_and_bool_is_strict():
    assert calls_match({"name": "a.b", "arguments": {"x": 1, "y": ""}}, {"name": "a.b", "arguments": {"x": 1}}, set())
    assert not calls_match({"name": "a.b", "arguments": {"on": 1}}, {"name": "a.b", "arguments": {"on": True}}, set())


def test_bipartite_matching_counts_each_gold_once():
    gold = [{"name": "a.b", "arguments": {"x": 1}}, {"name": "a.b", "arguments": {"x": 2}}]
    pred = [{"name": "a.b", "arguments": {"x": 2}}, {"name": "a.b", "arguments": {"x": 2}},
            {"name": "a.b", "arguments": {"x": 1}}]
    assert len(match_calls(pred, gold, lambda n: set())) == 2
