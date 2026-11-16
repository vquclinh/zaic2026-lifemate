"""The Docker guide mounts the folder that holds the split (/data/<split>/...) and wants a `time` field per line."""
from pathlib import Path

import pytest
from conftest import needs_data

from lifemate.config import load_config
from lifemate.io.dataset import find_split_dir
from lifemate.runtime.pipeline import run_split


def _split(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True)
    (folder / f"{name}.jsonl").write_text("", encoding="utf-8")
    (folder / f"{name}_tools_catalog.json").write_text("{}", encoding="utf-8")
    return folder


def test_find_split_dir_accepts_split_or_parent(tmp_path):
    split = _split(tmp_path / "data" / "toy_split", "toy_split")
    assert find_split_dir(split) == split
    assert find_split_dir(tmp_path / "data") == split


def test_find_split_dir_refuses_ambiguous_or_empty(tmp_path):
    _split(tmp_path / "data" / "a", "a")
    _split(tmp_path / "data" / "b", "b")
    with pytest.raises(FileNotFoundError, match="several splits"):
        find_split_dir(tmp_path / "data")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no split"):
        find_split_dir(tmp_path / "empty")


@needs_data
def test_run_split_from_mount_parent(train, dev_ids, tmp_path, capsys):
    split, _, _ = train
    mount = tmp_path / "data"
    mount.mkdir()
    (mount / split.name).symlink_to(split.split_dir, target_is_directory=True)
    config = load_config(None, ["asr.kind=gold", "llm.kind=oracle", "runtime.log_dir=null",
                                "runtime.sample_seconds=null", "agent.rules=[]"])
    ids = dev_ids[:5]
    lines = run_split(config, mount, tmp_path / "result" / "submission.jsonl", ids)
    assert [line["id"] for line in lines] == ids
    assert all(set(line) == {"id", "tool_calls", "state_hash", "time"} and isinstance(line["time"], int)
               for line in lines)
    assert (tmp_path / "result" / "submission.jsonl").is_file()
    out = capsys.readouterr().out
    assert "load model:" in out and "predict: 5 samples" in out
