"""Round 23: second recogniser (lifemate/asr/gipformer.py) and its step-0 report (eval/asr_second.py).
All sentences are invented."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from eval import asr_second as A
from lifemate.asr import build_asr
from lifemate.asr import gipformer as G


def _touch(folder, *names):
    for n in names:
        (folder / n).write_bytes(b"x")


def test_model_files_gipformer_names(tmp_path):
    _touch(tmp_path, "encoder.onnx", "decoder.onnx", "joiner.onnx", "encoder.int8.onnx", "decoder.int8.onnx",
           "joiner.int8.onnx", "tokens.txt")
    fp32 = G.model_files(tmp_path, "fp32")
    int8 = G.model_files(tmp_path, "int8")
    assert fp32["encoder"].endswith("/encoder.onnx") and fp32["tokens"].endswith("/tokens.txt")
    assert int8["joiner"].endswith("/joiner.int8.onnx")


def test_model_files_icefall_names_and_errors(tmp_path):
    _touch(tmp_path, "encoder-epoch-9-avg-1.onnx", "decoder-epoch-9-avg-1.onnx", "joiner-epoch-9-avg-1.onnx",
           "encoder-epoch-9-avg-1.int8.onnx", "tokens.txt")
    files = G.model_files(tmp_path, "fp32")
    assert files["encoder"].endswith("encoder-epoch-9-avg-1.onnx")
    with pytest.raises(FileNotFoundError):
        G.model_files(tmp_path, "int8")  # no int8 decoder
    with pytest.raises(ValueError):
        G.model_files(tmp_path, "fp16")


def test_gipformer_backend_with_fake_sherpa(tmp_path, monkeypatch):
    _touch(tmp_path, "encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
    built = {}

    class Stream:
        def __init__(self):
            self.result = types.SimpleNamespace(text="")
            self.n = 0

        def accept_waveform(self, sr, audio):
            assert sr == 16000
            self.n = len(audio)

    class Recognizer:
        @classmethod
        def from_transducer(cls, **kw):
            built.update(kw)
            return cls()

        def create_stream(self):
            return Stream()

        def decode_streams(self, streams):
            for s in streams:
                s.result.text = f"  bật đèn   phòng {s.n} "

    monkeypatch.setitem(sys.modules, "sherpa_onnx", types.SimpleNamespace(OfflineRecognizer=Recognizer))
    monkeypatch.setattr(G, "load_for_asr", lambda p, opts=None: np.zeros(int(p), dtype=np.float32))
    asr = build_asr("gipformer", model_dir=str(tmp_path), batch_size=2)
    out = asr.transcribe(["3", "5", "7"], nbest=3, contexts=["ignored"] * 3)
    assert out == [["bật đèn phòng 3"], ["bật đèn phòng 5"], ["bật đèn phòng 7"]]
    assert built["feature_dim"] == 80 and built["decoding_method"] == "modified_beam_search"
    assert built["encoder"].endswith("encoder.onnx")


def test_spoken_normalisation():
    assert A.spoken("Đặt báo thức 6:30 nhé") == A.spoken("đặt báo thức sáu giờ ba mươi nhé")
    assert A.spoken("chuyển 25 nghìn") == A.spoken("chuyển hai mươi lăm nghìn") == A.spoken("chuyển hai mươi nhăm ngàn")
    assert A.plain("Mở quạt, số 2!") == ["mở", "quạt", "số", "2"]


def test_slot_list():
    base = ["Hẹn gặp chị Mơ lúc ba giờ.", "Hẹn gặp chị Mơ lúc ba giờ!", "hẹn gặp chị Mơ lúc bà giờ"]
    assert A.slot_list(base, "hẹn gặp chị mơ lúc ba giờ", 3) == base  # same words as hypothesis 1: unchanged
    assert A.slot_list(base, "hẹn gặp chị nơ lúc ba giờ", 3) == base[:2] + ["hẹn gặp chị nơ lúc ba giờ"]
    assert A.slot_list(base, "hẹn gặp chị nơ lúc ba giờ", 1) == ["hẹn gặp chị nơ lúc ba giờ"]
    assert A.slot_list(base[:1], "hẹn gặp chị nơ lúc ba giờ", 3) == base[:1] + ["hẹn gặp chị nơ lúc ba giờ"]
    assert A.slot_list(base, "", 3) == base


def test_compare_counts_spans_and_requests():
    samples = [{"id": "x1", "audio_text": "Tắt quạt phòng khách giúp em"},
               {"id": "x2", "audio_text": "Nhắc em mua sữa lúc 7 giờ tối"},
               {"id": "x3", "audio_text": "Gọi cho anh Tùng"}]
    base = {"x1": {"final_nbest": ["Tắt quạt phòng khác giúp em", "Tắt quạt phòng khách giúp em"]},
            "x2": {"final_nbest": ["Nhắc em mua sữa lúc 7 giờ tối"]},
            "x3": {"final_nbest": ["Gọi cho anh Tòng", "Gọi cho anh Tòn"]}}
    second = {"x1": {"final_nbest": ["tắt quạt phòng khác giúp em"]},
              "x2": {"final_nbest": ["nhắc em mua sữa lúc bảy giờ tối"]},
              "x3": {"final_nbest": ["gọi cho anh tùng"]}}
    res = A.compare(samples, base, second, slot=3)
    assert res["n"] == 3
    r = res["requests"]
    assert r["base_exact"] == 2 and r["second_exact"] == 2 and r["only_second_exact"] == 1
    assert r["only_base_exact"] == 1 and res["ids_new_exact"] == ["x3"] and res["ids_lost_exact"] == ["x1"]
    s = res["spans"]
    assert s["spans"] == 2 and s["in_base"] == 1 and s["only_second"] == 1 and s["nowhere"] == 0
    assert res["errors"]["oracle_slot"]["spoken"] == 0 and res["errors"]["oracle"]["spoken"] == 1
    text, ok = A.report(res, "toy", 3, 0.15, 0.9)
    assert ok and "GATE PASS" in text and "| all | 2 | 1 | 1 | 1 | 0 |" in text


def test_compare_skips_missing_ids():
    samples = [{"id": "y1", "audio_text": "Mở cửa"}, {"id": "y2", "audio_text": "Đóng cửa"}]
    res = A.compare(samples, {"y1": {"final_nbest": ["Mở cửa"]}}, {"y1": {"final_nbest": ["mở cửa"]},
                                                                  "y2": {"final_nbest": ["đóng cửa"]}}, 3)
    assert res["n"] == 1
    text, ok = A.report(res, "toy", 3, 0.15, 0.9)
    assert not ok and "GATE FAIL" in text
