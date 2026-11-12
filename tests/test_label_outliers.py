"""eval/splits/train_label_outliers.txt: train requests whose gold answer departs from the convention of its own
family (round 25 label review: it12 answered every train_fit_seen request four times, the always-wrong and mixed ones
were read against the other gold answers of the same kind). Two give weather.get_forecast the profile city although
the request names no place (54 other forecasts without a named place pass no location), one cancels on a rain
condition without reading the weather, one sends to a chat id that no result shows (scripts/lint_labels.py id_source).
train_fit_clean.txt is train_fit_seen.txt without them: new training sets and GRPO pools are built from it.
"""
from __future__ import annotations

from pathlib import Path

SPLITS = Path(__file__).resolve().parents[1] / "eval" / "splits"
ids = lambda name: [x for x in (SPLITS / name).read_text().split() if x]


def test_clean_list_is_fit_seen_without_the_outliers():
    seen, clean, out = ids("train_fit_seen.txt"), ids("train_fit_clean.txt"), set(ids("train_label_outliers.txt"))
    assert out and out <= set(seen)
    assert clean == [x for x in seen if x not in out]


def test_clean_list_keeps_dev_and_unseen_out():
    held = set(ids("train_dev.txt")) | set(ids("train_dev_unseen.txt"))
    assert not held & set(ids("train_fit_clean.txt")) and not held & set(ids("train_label_outliers.txt"))
