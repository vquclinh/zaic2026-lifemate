"""Split detection and sample reading.

A split folder looks like this (train, public_test and private_test share the layout):

    <split_dir>/
        <split>.jsonl
        <split>_tools_catalog.json
        <split>_environment/<id>/state.json     # never opened by our code, only by zaic_tools
        audio/<id>/<id>.wav, <id>_u1.wav, ...
        zaic_tools/

At scoring time the organisers mount the split folder itself at /data, so the split name is read from the
`<split>.jsonl` file name rather than from the folder name.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

IGNORED_JSONL = {"sample_submission.jsonl", "submission.jsonl"}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def detect_split(split_dir: str | Path) -> str:
    """Name of the split stored in `split_dir`, taken from its `<split>.jsonl` file."""
    split_dir = Path(split_dir)
    # "._*" files are macOS AppleDouble metadata that appear when a zip made on a Mac is extracted elsewhere.
    names = sorted(
        p.stem for p in split_dir.glob("*.jsonl") if p.name not in IGNORED_JSONL and not p.name.startswith("._")
    )
    for name in names:
        if (split_dir / f"{name}_tools_catalog.json").is_file():
            return name
    if len(names) == 1:
        return names[0]
    raise FileNotFoundError(f"cannot find <split>.jsonl with a matching catalog in {split_dir}")


@dataclass
class Split:
    """One split folder. `samples` keeps the file order, which is also the submission order."""

    split_dir: Path
    name: str
    samples: list[dict] = field(repr=False)

    @classmethod
    def load(cls, split_dir: str | Path, name: str | None = None) -> "Split":
        split_dir = Path(split_dir).resolve()
        name = name or detect_split(split_dir)
        samples = read_jsonl(split_dir / f"{name}.jsonl")
        return cls(split_dir=split_dir, name=name, samples=samples)

    @property
    def catalog_path(self) -> Path:
        return self.split_dir / f"{self.name}_tools_catalog.json"

    @property
    def has_labels(self) -> bool:
        return bool(self.samples) and "label" in self.samples[0]

    def by_id(self) -> dict[str, dict]:
        return {s["id"]: s for s in self.samples}

    def subset(self, ids) -> list[dict]:
        wanted = set(ids)
        return [s for s in self.samples if s["id"] in wanted]

    def audio_path(self, relative: str) -> Path:
        return self.split_dir / relative


@dataclass
class UserTurn:
    """A user turn to transcribe. `index` is the position in the conversation; the final request comes last."""

    index: int
    audio: str  # path relative to the split folder
    is_final: bool
    reference: str | None = None  # audio_text, train only


def user_turns(sample: dict) -> list[UserTurn]:
    """Every user turn of a sample in conversation order: the history turns, then the final request."""
    turns = []
    for i, turn in enumerate(sample.get("history") or []):
        if turn.get("role") == "user" and turn.get("audio"):
            turns.append(UserTurn(index=i, audio=turn["audio"], is_final=False, reference=turn.get("audio_text")))
    turns.append(UserTurn(index=len(sample.get("history") or []), audio=sample["audio"], is_final=True,
                          reference=sample.get("audio_text")))
    return turns


def iter_assistant_calls(sample: dict) -> Iterator[tuple[dict, dict | None]]:
    """(call, result) pairs of the assistant turns in the history, in order."""
    for turn in sample.get("history") or []:
        if turn.get("role") != "assistant":
            continue
        calls = turn.get("tool_calls") or []
        results = turn.get("tool_results") or []
        for i, call in enumerate(calls):
            yield call, (results[i] if i < len(results) else None)
