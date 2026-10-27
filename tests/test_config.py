from pathlib import Path

import pytest

from lifemate.config import load_config

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_configs_load(path):
    config = load_config(path)
    assert config.name


def test_overrides():
    config = load_config(CONFIGS[0], ["llm.args.votes=5", "runtime.sample_seconds=null", "asr.kind=gold"])
    assert config.llm.args["votes"] == 5 and config.runtime.sample_seconds is None and config.asr.kind == "gold"


def test_unknown_key_is_an_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("agent: {max_stepz: 3}\n")
    with pytest.raises(ValueError):
        load_config(bad)
