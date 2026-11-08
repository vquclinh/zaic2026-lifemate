"""Shared fixtures. Tests that need the organiser data are skipped unless LIFEMATE_DATA_ROOT points to the folder
holding train/ and public_test/ (the data is never committed)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATA_ROOT = os.environ.get("LIFEMATE_DATA_ROOT")
needs_data = pytest.mark.skipif(not DATA_ROOT, reason="set LIFEMATE_DATA_ROOT to run tests on the organiser data")


def _load(name):
    from lifemate.io.catalog import Catalog
    from lifemate.io.dataset import Split
    from lifemate.io.zaic import load_zaic_tools
    split = Split.load(Path(DATA_ROOT) / name)
    return split, Catalog.load(split.catalog_path), load_zaic_tools(split.split_dir, split.name)


@pytest.fixture(scope="session")
def train():
    if not DATA_ROOT:
        pytest.skip("LIFEMATE_DATA_ROOT not set")
    return _load("train")


@pytest.fixture(scope="session")
def public():
    if not DATA_ROOT:
        pytest.skip("LIFEMATE_DATA_ROOT not set")
    return _load("public_test")


@pytest.fixture(scope="session")
def dev_ids():
    path = Path(__file__).resolve().parents[1] / "eval" / "splits" / "train_dev.txt"
    return [x for x in path.read_text().split() if x]
