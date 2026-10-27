"""Per-sample and per-split scoring.

    s_i = 1[gold empty and submission empty]                         if the gold list is empty
    s_i = 1[hash == gold hash] * F1(M, U, |G|)                        otherwise

with P = M / (M + U), R = M / |G|, U = submitted calls left unmatched (rejected calls included). The gold hash is
obtained by replaying the gold calls in a fresh environment of the same split's zaic_tools.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .matching import match_calls


@dataclass
class SampleScore:
    id: str
    score: float
    f1: float  # F1 without the hash gate (the official tie-break)
    hash_ok: bool
    matched: int
    unmatched: int
    gold_calls: int
    pred_calls: int

    def to_dict(self) -> dict:
        return asdict(self)


def score_calls(sample_id: str, pred_calls: list[dict], pred_hash: str, gold_calls: list[dict], gold_hash: str,
                fuzzy_of, mode: str = "whitespace") -> SampleScore:
    hash_ok = pred_hash == gold_hash
    if not gold_calls:
        ok = not pred_calls
        return SampleScore(sample_id, float(ok), float(ok), hash_ok, 0, len(pred_calls), 0, len(pred_calls))
    pairs = match_calls(pred_calls, gold_calls, fuzzy_of, mode)
    m = len(pairs)
    u = len(pred_calls) - m
    if m == 0:
        f1 = 0.0
    else:
        p, r = m / (m + u), m / len(gold_calls)
        f1 = 2 * p * r / (p + r)
    return SampleScore(sample_id, f1 if hash_ok else 0.0, f1, hash_ok, m, u, len(gold_calls), len(pred_calls))


class Scorer:
    """Scores submissions on a labelled split (train, or synthetic data with inline states)."""

    def __init__(self, zaic, catalog, mode: str = "whitespace"):
        self.zaic = zaic
        self.catalog = catalog
        self.mode = mode
        self._gold_hash: dict[str, str] = {}

    def fuzzy_of(self, name: str) -> set[str]:
        return self.catalog.fuzzy_params(name)

    def gold_hash(self, sample: dict) -> str:
        sid = sample["id"]
        if sid not in self._gold_hash:
            env = self.zaic.tool_env(sid)
            for call in sample["label"]["tool_calls"]:
                env.call(call["name"], call.get("arguments") or {})
            self._gold_hash[sid] = env.get_state_hash()
        return self._gold_hash[sid]

    def replay_hash(self, sample: dict, calls: list[dict]) -> str:
        """Hash obtained by replaying `calls` from the initial state, as the organisers do."""
        env = self.zaic.tool_env(sample["id"])
        for call in calls:
            env.call(call.get("name", ""), call.get("arguments") or {})
        return env.get_state_hash()

    def score(self, sample: dict, pred_calls: list[dict], pred_hash: str | None = None) -> SampleScore:
        if pred_hash is None:
            pred_hash = self.replay_hash(sample, pred_calls)
        return score_calls(sample["id"], pred_calls, pred_hash, sample["label"]["tool_calls"],
                           self.gold_hash(sample), self.fuzzy_of, self.mode)

    def score_submission(self, samples: list[dict], submission: dict[str, dict], replay: bool = True) -> list[SampleScore]:
        """`submission` maps id -> {"tool_calls", "state_hash"}. With replay=True the hash is recomputed from the calls
        (what the organisers' re-run does); a missing line scores as an empty submission."""
        out = []
        for s in samples:
            row = submission.get(s["id"], {"tool_calls": [], "state_hash": None})
            calls = row.get("tool_calls") or []
            out.append(self.score(s, calls, None if replay else row.get("state_hash")))
        return out


def summarize(scores: list[SampleScore]) -> dict:
    n = len(scores) or 1
    return {
        "n": len(scores),
        "score": sum(s.score for s in scores) / n,
        "f1_no_hash": sum(s.f1 for s in scores) / n,
        "hash_acc": sum(s.hash_ok for s in scores) / n,
    }
