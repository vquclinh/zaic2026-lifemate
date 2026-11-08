"""The synthetic turns of scripts/train_asr.py: the epochs walk through them without repeats."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_asr


def _data(n_real: int, n_extra: int, ratio: float):
    d = train_asr.TurnData.__new__(train_asr.TurnData)
    d.real = [("real", str(i), "") for i in range(n_real)]
    d.extra = [("tts", str(i), "") for i in range(n_extra)]
    d.n_extra = min(len(d.extra), round(ratio * len(d.real)))
    d.seed = 2026
    return d


def test_epochs_cover_the_synthetic_turns_once():
    d = _data(10, 30, 1.0)
    seen = []
    for epoch in range(3):
        d.set_epoch(epoch)
        assert d.items[:10] == d.real and len(d.items) == 20
        seen += [x[1] for x in d.items[10:]]
    assert sorted(seen, key=int) == [str(i) for i in range(30)]


def test_wraps_after_the_last_turn():
    d = _data(10, 15, 1.0)
    d.set_epoch(1)
    assert len(d.items) == 20 and len({x[1] for x in d.items[10:]}) == 10
