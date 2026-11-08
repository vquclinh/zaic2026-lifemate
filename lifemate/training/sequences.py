"""Token sequences for training, built by the renderer that serves the model (llm/chat.py).

- SFT: one sequence per trajectory in incremental mode, with labels on every target action and its end-of-turn
  token; in template mode one sequence per target action (the context of each step is rendered separately).
- DPO: a prompt (messages) with a chosen and a rejected action; each side is the prompt ids followed by the action
  and the end-of-turn token, and only the action tokens count in the log-probability.

Mixtures: `--data file[:weight]` repeats a file `weight` times (a fraction keeps a seeded random part of it).
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from ..llm.chat import ChatRenderer


@dataclass
class Sequence:
    ids: list[int]
    labels: list[int]
    meta: dict = field(default_factory=dict)

    @property
    def n_targets(self) -> int:
        return sum(1 for x in self.labels if x != -100)


def sft_sequences(renderer: ChatRenderer, row: dict) -> list[Sequence]:
    messages, targets = row["messages"], row.get("targets")
    if targets is None:
        targets = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not targets:
        return []
    meta = {"id": row.get("id"), "source": row.get("source")}
    if renderer.mode == "incremental":
        ids, labels = renderer.training_ids(messages[: max(targets) + 1], targets)
        return [Sequence(ids, labels, meta)]
    out = []
    for i in targets:
        ids, labels = renderer.training_ids(messages[: i + 1])
        out.append(Sequence(ids, labels, meta))
    return out


def action_sequence(renderer: ChatRenderer, prompt_ids: list[int], action: str) -> Sequence:
    tokens = renderer.encode(action) + renderer.eos_ids()
    return Sequence(prompt_ids + tokens, [-100] * len(prompt_ids) + tokens)


def pair_sequences(renderer: ChatRenderer, row: dict) -> tuple[Sequence, Sequence]:
    """Chosen and rejected sequences of a preference row {"messages", "chosen", "rejected"}."""
    prompt = renderer.prompt_ids(row["messages"])
    return action_sequence(renderer, prompt, row["chosen"]), action_sequence(renderer, prompt, row["rejected"])


def read_mixture(specs: list[str], seed: int = 0) -> list[dict]:
    """Rows of `file[:weight]` specs: weight 2 repeats a file twice, 0.5 keeps a random half."""
    rng = random.Random(seed)
    rows = []
    for spec in specs:
        path, w = spec, 1.0
        head, sep, tail = spec.rpartition(":")
        if sep and re.fullmatch(r"\d+(\.\d+)?", tail):
            path, w = head, float(tail)
        with open(path, encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]
        whole, part = int(w), w - int(w)
        rows += data * whole
        if part > 0:
            rows += rng.sample(data, round(part * len(data)))
    return rows


def groups(items: list, size: int, seed: int) -> list[list]:
    """Shuffled groups of `size` items (gradient accumulation steps); the last partial group is kept."""
    order = list(items)
    random.Random(seed).shuffle(order)
    return [order[i:i + size] for i in range(0, len(order), size)]
