"""The dev guard of scripts/build_sft.py and its one exception, the final fit on all labelled requests."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_sft as B

DEV = {"t2", "t5"}


def test_dev_samples_and_their_copies_are_refused():
    B.refuse_dev([{"id": "t1"}, {"id": "c1", "source_id": "t3"}], DEV)
    with pytest.raises(AssertionError):
        B.refuse_dev([{"id": "t1"}, {"id": "t2"}], DEV)
    with pytest.raises(AssertionError):
        B.refuse_dev([{"id": "c9", "source_id": "t5"}], DEV)   # a copy made from a dev sample


def test_the_final_fit_lets_dev_in_and_says_so(capsys):
    B.refuse_dev([{"id": "t1"}, {"id": "t2"}, {"id": "c9", "source_id": "t5"}], DEV, final_fit=True)
    assert "2 dev samples" in capsys.readouterr().out
