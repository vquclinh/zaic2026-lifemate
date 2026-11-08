"""Replays gold calls through the guard, to prove that the hard checks never block a correct call and to measure how
often the soft checks would fire on a correct call (each soft rejection costs one extra decoding step)."""
from __future__ import annotations

from collections import Counter

from ..io.catalog import Catalog
from ..prompt.id_index import IdIndex
from .checks import Guard, GuardConfig


def calibrate(samples: list[dict], catalog: Catalog, zaic, config: GuardConfig | None = None,
              grounding_of=None, snapper_of=None) -> dict:
    """`grounding_of(sample)` gives the Grounding of a sample (needed when config.check_grounding is on);
    `snapper_of(sample)` its Snapper: a gold value that snapping would change is counted as "snap"."""
    config = config or GuardConfig()
    fired: Counter = Counter()
    examples: dict[str, list] = {}
    n_calls = 0
    for sample in samples:
        gold = (sample.get("label") or {}).get("tool_calls") or []
        env = zaic.tool_env(sample["id"])
        guard = Guard(catalog, sample["context"].get("installed_apps") or {}, env.validate,
                      IdIndex.from_history(sample.get("history") or []), config,
                      grounding=grounding_of(sample) if grounding_of else None,
                      snapper=snapper_of(sample) if snapper_of else None)
        for call in gold:
            n_calls += 1
            if guard.snapper is not None:
                _, changed = guard.snapper.snap_call(catalog, call)
                if changed:
                    fired["snap"] += 1
                    examples.setdefault("snap", []).append({"id": sample["id"], "call": call, "changed": changed})
            verdict = guard.check(call)
            if not verdict.ok:
                tag = ("soft:" if verdict.soft else "hard:") + verdict.check
                fired[tag] += 1
                examples.setdefault(tag, []).append({"id": sample["id"], "call": call, "error": verdict.error})
                if verdict.soft:  # the model would insist; the second try passes
                    verdict = guard.check(call)
            result = env.call(call["name"], call.get("arguments") or {})
            guard.record(call, result)
    return {"samples": len(samples), "gold_calls": n_calls, "fired": dict(fired), "examples": examples}
