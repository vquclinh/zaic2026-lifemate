"""Round 17: n-gram rescoring of the N-best (lifemate/asr/ngram.py, runtime/pipeline.py rescore_cache). Invented data."""
import json
import math

from lifemate.asr.base import Transcripts
from lifemate.asr.ngram import (KneserNey, RescoreParams, Rescorer, canon_words, context_text, load_rescorer,
                                read_integer)
from lifemate.config import load_config
from lifemate.runtime.pipeline import rescore_cache

CORPUS = ["nhắn tin cho lan là tối nay ăn cơm nhà nhé", "đặt báo thức sáu giờ sáng mai nhé",
          "tắt đèn phòng ngủ giúp tôi", "nhắn cho minh là tối nay ăn cơm nhà", "bật điều hoà phòng ngủ 26 độ"]


def test_numbers_are_read_out():
    assert canon_words("Đón trước 45 phút, 8 giờ kém 15") == \
        "đón trước bốn mươi năm phút tám giờ kém mười năm".split()
    assert canon_words("1.234.000 đồng") == "một triệu hai trăm ba mươi bốn nghìn đồng".split()
    assert canon_words("hai mươi mốt, 21") == "hai mươi một hai mươi một".split()
    assert canon_words("105, một trăm lẻ năm") == "một trăm linh năm một trăm linh năm".split()
    assert canon_words("38,5 độ lúc 7h30") == "ba mươi tám phẩy năm độ lúc bảy giờ ba mươi".split()
    assert read_integer("0912") == ["không", "chín", "một", "hai"]
    assert read_integer("2026") == "hai nghìn không trăm hai mươi sáu".split()


def test_kneser_ney_is_a_distribution():
    lm = KneserNey([canon_words(s) for s in CORPUS], 3)
    vocab = [g[0] for g in lm.counts[1]] + ["chưa_thấy"]
    for history in (("<s>", "<s>"), ("tối", "nay"), ("xa", "lạ")):
        total = sum(lm.prob(history, w) for w in vocab if w != "chưa_thấy")
        assert 0.97 < total + lm.prob(history, "chưa_thấy") * (lm.vocab - len(lm.counts[1])) <= 1.0001
    assert lm.logprob(canon_words("tối nay ăn cơm nhà")) > lm.logprob(canon_words("tối nay ăn cơm nhà"[::-1]))


def test_rescoring_moves_the_in_domain_hypothesis_up_and_ignores_number_spelling():
    r = Rescorer(CORPUS, RescoreParams(alpha=1.0))
    nbest = ["Nhắn cho Minh là có nay ăn cơm nhà nhé.", "Nhắn cho Minh là tối nay ăn cơm nhà nhé."]
    assert r.rescore(nbest) == nbest[::-1]
    same = ["Bật điều hoà phòng ngủ hai sáu độ.", "Bật điều hoà phòng ngủ 26 độ."]
    assert canon_words(same[0]) != canon_words(same[1]) or r.rescore(same) == same
    spelled = ["Đặt báo thức 6 giờ sáng mai nhé.", "Đặt báo thức sáu giờ sáng mai nhé."]
    assert r.rescore(spelled) == spelled   # same words once read out: the 1-best stays
    assert r.rescore(["một câu"]) == ["một câu"]


def test_context_bonus_and_context_text():
    sample = {"history": [{"role": "user", "audio": "a.wav", "audio_text": "REFERENCE NOT USED"},
                          {"role": "assistant", "text": "Có hai người tên Hùng.",
                           "tool_calls": [{"name": "contacts.search", "arguments": {"query": "Hùng"}}],
                           "tool_results": [{"contacts": [{"name": "Phạm Hùng"}]}]}],
              "context": {"user_profile": {"name": "Em Linh"}}}
    text = context_text(sample, {0: "tìm anh hùng"})
    assert "REFERENCE" not in text and "Phạm Hùng" in text and "tìm anh hùng" in text and "Em Linh" in text
    nbest = ["Gọi cho Phạm Mùng nhé.", "Gọi cho Phạm Hùng nhé."]
    assert Rescorer(CORPUS, RescoreParams(alpha=0.0)).rescore(nbest, text) == nbest
    assert Rescorer(CORPUS, RescoreParams(alpha=0.0, gamma=2.0)).rescore(nbest, text) == nbest[::-1]


def test_config_and_pipeline(tmp_path):
    assert load_rescorer({}) is None and load_config(None).asr.lm == {}
    corpus, params = tmp_path / "corpus.txt", tmp_path / "params.json"
    corpus.write_text("\n".join(CORPUS) + "\n", encoding="utf-8")
    params.write_text(json.dumps({"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "order": 3}), encoding="utf-8")
    config = load_config(None, [f"asr.lm.corpus={corpus}", f"asr.lm.params={params}"])
    assert math.isclose(load_rescorer(config.asr.lm).params.alpha, 1.0)
    cached = {"s1": Transcripts(final_nbest=["Nhắn cho Minh là có nay ăn cơm nhà nhé.",
                                             "Nhắn cho Minh là tối nay ăn cơm nhà nhé."]),
              "s2": Transcripts(final_nbest=["Tắt đèn phòng ngủ giúp tôi."])}
    out = rescore_cache(config, [{"id": "s1"}, {"id": "s2"}], cached)
    assert out["s1"].final_nbest[0].startswith("Nhắn cho Minh là tối") and out["s2"] is cached["s2"]
    assert cached["s1"].final_nbest[0].startswith("Nhắn cho Minh là có")   # the cache keeps the recogniser's order
    assert rescore_cache(load_config(None), [{"id": "s1"}], cached) is cached
