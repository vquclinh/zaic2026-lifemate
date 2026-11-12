"""Group-relative policy optimisation (GRPO) of the agent adapter on its own sampled trajectories (round 9).

One iteration: the current adapter answers each training request G times (scripts/rollouts.py --sampled: the real
agent, one fresh ToolEnv session per answer, temperature 1, no top-p / top-k cut, so the samples come from the policy
itself); every answer is scored with the competition metric (1[state hash] x F1); then one update of the adapter
(scripts/grpo_train.py). The choices, with the papers they come from:

- reward = the leaderboard score of the whole answer (outcome reward, as in RAGEN/StarPO for multi-turn agents,
  arXiv 2504.20073); ToolRL (NeurIPS 2025) and Tool-N1 (ICLR 2026) score single steps against gold calls, which
  would penalise a valid other order of calls and the reads the agent adds; the final score has neither problem;
- advantage = reward - mean reward of the group (the answers to the same request), without dividing by the group's
  standard deviation (Dr. GRPO, arXiv 2503.20783: the division over-weights requests that are almost always right
  or almost always wrong);
- groups whose answers all have the same score carry no signal and are left out (DAPO's dynamic sampling, arXiv
  2503.14476; RAGEN keeps the requests with the highest reward spread for the same reason);
- clipped importance ratio with a wider upper clip, eps_low 0.2 / eps_high 0.28 (DAPO "clip-higher"), averaged over
  all action tokens of a mini-batch ("token-level" loss, DAPO; no division by each answer's own length, Dr. GRPO);
- an optional KL penalty to the starting adapter (soup70) with the k3 estimator (DeepSeekMath, the GRPO paper:
  beta 0.04; Tool-N1: 1e-3; DAPO, Dr. GRPO and ToolRL use none);
- the "old" log-probabilities of the ratio are recomputed by the trainer before the first update of the iteration,
  so they come from the same model code as the new ones (as veRL does); the sampler's own log-probabilities are
  only used to check that trainer and sampler run the same policy.

Only the actions the policy produced and the conversation kept as they were sampled are trained on: the plan and
every action that was neither turned down by the guard nor unparsable (training/trajectories.py, targets), and only
when the conversation holds exactly the sampled text and the sampled tokens (an action the agent rewrote, such as a
snapped name, or a token sequence that re-tokenises differently, would train on tokens the policy did not sample;
such answers are left out and counted).
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..agent.plan import parse_plan


def read_ids(path) -> set[str]:
    return {x.strip() for x in Path(path).read_text().splitlines() if x.strip()}


MEASURE_SPLITS = ("train_dev.txt", "train_dev_unseen.txt")
REAL_HALVES = ("a", "b")


def real_half_ids(real_half: str | None, splits_dir) -> set[str]:
    """The measuring requests a run may train on: none by default; the requests of half "a" or "b" of the two-half
    swap (round 28: eval/splits/real_half_<x>.txt, scripts/real_halves.py; the run is then measured on the other half
    only); every one with "all" (the final fit: nothing real is left to measure it on)."""
    if real_half is None:
        return set()
    if real_half == "all":
        return set().union(*(read_ids(Path(splits_dir) / name) for name in MEASURE_SPLITS))
    if real_half not in REAL_HALVES:
        raise SystemExit(f"--real-half takes a, b or all, not {real_half!r}")
    return read_ids(Path(splits_dir) / f"real_half_{real_half}.txt")


def allowed_ids(paths, splits_dir, real_half: str | None = None) -> set[str]:
    """The training requests: the union of the id files `paths` (train_fit_seen, and the ids of synthetic training
    splits whose carriers are training requests). An id of a measurement set (dev, unseen) is refused, except those
    of `real_half` (real_half_ids)."""
    allowed = set().union(*(read_ids(p) for p in paths))
    measured = set().union(*(read_ids(Path(splits_dir) / name) for name in MEASURE_SPLITS))
    leaked = (allowed & measured) - real_half_ids(real_half, splits_dir)
    if leaked:
        raise SystemExit(f"the allowed training ids contain measurement ids, e.g. {sorted(leaked)[:3]}"
                         + (f" (outside half {real_half})" if real_half else ""))
    return allowed


def read_rows(paths) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def source_id(row: dict) -> str:
    return row.get("source_id") or row["id"]


def check_training_rows(rows: list[dict], allowed: set[str]) -> None:
    """Every row must be a training rollout (not a measurement) of a request whose source is in `allowed`
    (train_fit_seen: no dev, no unseen-app and no held-out-app request)."""
    measure = [r["id"] for r in rows if r.get("measure")]
    if measure:
        raise SystemExit(f"measurement rollouts are never training data, e.g. {measure[:3]}")
    outside = [r["id"] for r in rows if source_id(r) not in allowed]
    if outside:
        raise SystemExit(f"{len(outside)} rollouts are not from the training requests, e.g. {outside[:3]}")


def group_advantages(rows: list[dict], min_group: int = 2) -> tuple[list[dict], dict]:
    """Rows of the groups with a reward spread, each with "reward" and "advantage" (reward - group mean), and counts.

    A rollout that failed with an error is left out of its group (its score says nothing about the policy); a group
    with fewer than `min_group` answers left is dropped. Rows whose advantage is 0 have no policy-gradient term and
    are left out as well."""
    groups: dict[str, list[dict]] = defaultdict(list)
    stats = Counter()
    for r in rows:
        if r.get("error"):
            stats["errors"] += 1
            continue
        groups[r["id"]].append(r)
    kept, rewards = [], []
    for sid in sorted(groups):
        members = groups[sid]
        scores = [float(r["score"]) for r in members]
        rewards += scores
        stats["groups"] += 1
        if len(members) < min_group:
            stats["groups too small"] += 1
            continue
        if max(scores) - min(scores) < 1e-9:
            stats["all perfect" if scores[0] >= 1.0 else ("all zero" if scores[0] <= 0.0 else "all equal")] += 1
            continue
        stats["mixed"] += 1
        mean = sum(scores) / len(scores)
        for r, s in zip(members, scores):
            if abs(s - mean) < 1e-9:
                stats["zero advantage"] += 1
                continue
            kept.append({**r, "reward": s, "advantage": s - mean, "group_mean": mean, "group_size": len(members)})
    out = dict(stats)
    out["rollouts"] = len(rows)
    out["mean reward"] = sum(rewards) / len(rewards) if rewards else float("nan")
    out["trained rollouts"] = len(kept)
    return kept, out


def decoded_actions(row: dict) -> dict[int, dict] | None:
    """The decode call behind each assistant message of a rollout row (scripts/rollouts.py --sampled).

    The agent decodes the plan first (when the plan step is on), then one action per step. Every step except the
    stop adds its action to the conversation, and the trajectory ends with the stop action (training/trajectories.py,
    final_messages), so the assistant messages follow the decode calls in order. A plan that did not parse leaves
    no message (with one plan candidate, the agent keeps parse_plan of the decoded text: agent/plan.py, choose_plan);
    an unparsable output past the limit ends the turn without one (always the last call)."""
    sampled = row.get("sampled")
    if sampled is None:
        return None
    messages = row["messages"]
    assistant = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    offset = 0
    if row.get("plan"):
        offset = 0 if sampled and parse_plan(sampled[0].get("text") or "") is not None else 1
    if offset + len(assistant) > len(sampled):
        return None
    return {i: sampled[offset + k] for k, i in enumerate(assistant)}


def text_mismatch(row: dict) -> str | None:
    """None when every trained action of the row is exactly the text the policy decoded, else the reason."""
    calls = decoded_actions(row)
    if calls is None:
        return "no decode record" if row.get("sampled") is None else "more messages than decode calls"
    for i in row.get("targets") or []:
        call = calls.get(i)
        if call is None:
            return "target without a decode call"
        if call.get("text") != row["messages"][i].get("content"):
            return "rewritten action"
    return None


def token_match(sampled_ids: list[int], action_ids: list[int], eos_ids: list[int]) -> int | None:
    """How many of the trained tokens of an action the sampler's log-probability covers: the action tokens plus the
    end-of-turn token when the sampled ids are exactly those (the engine keeps the stop token in its output), the
    action tokens alone when it did not keep it; None when the sampled ids differ (another tokenisation)."""
    if list(sampled_ids) == list(action_ids) + list(eos_ids):
        return len(action_ids) + len(eos_ids)
    if list(sampled_ids) == list(action_ids):
        return len(action_ids)
    return None


def _cut(n: int, k: int) -> list[range]:
    """0..n-1 cut into k contiguous parts of nearly equal size."""
    size, extra = divmod(n, k)
    out, start = [], 0
    for j in range(k):
        end = start + size + (1 if j < extra else 0)
        out.append(range(start, end))
        start = end
    return out


def minibatches(n: int, k: int, seed: int) -> list[list[int]]:
    """Indices 0..n-1 shuffled and cut into min(k, n) parts of nearly equal size."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return [[order[j] for j in part] for part in _cut(n, max(1, min(k, n)))] if n else []


def iteration_prompts(pool: list[tuple[str, str]], size: int, iteration: int, seed: int) -> list[tuple[str, str]]:
    """The requests of iteration `iteration` (1, 2, ...): each pass over the pool is a new shuffle cut into
    ceil(len / size) nearly equal parts, one part per iteration, so every request comes back once per pass."""
    items = sorted(set(pool))
    if not items:
        return []
    parts = max(1, math.ceil(len(items) / max(1, size)))
    passes, part = divmod(iteration - 1, parts)
    random.Random(seed * 1009 + passes).shuffle(items)
    return [items[j] for j in _cut(len(items), parts)[part]]


K3_MAX = 10.0  # verl's low_var_kl clamps k3 to [-10, 10]


def token_loss(torch, logp, old, adv: float, eps_low: float, eps_high: float, ref=None, kl_coef: float = 0.0):
    """Per-token loss of one answer and its statistics.

    loss_t = -min(r_t A, clip(r_t, 1 - eps_low, 1 + eps_high) A) + kl_coef * min(k3_t, K3_MAX),
    r_t = exp(logp_t - old_t), k3_t = exp(ref_t - logp_t) - (ref_t - logp_t) - 1 (an unbiased, non-negative estimate
    of KL(policy || ref)). k3 grows like exp(ref_t - logp_t): one sampled token the policy finds far less likely than
    the reference made it 1e3 times its usual size in round 9 (KL 74.8, gradient norm 1349 before clipping, on one
    step), so it is capped at K3_MAX as verl's "low_var_kl" does (a capped token adds no KL gradient)."""
    ratio = torch.exp(logp - old)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    loss = -torch.minimum(ratio * adv, clipped * adv)
    stats = {"clipped": ((ratio > 1.0 + eps_high) & (adv > 0)) | ((ratio < 1.0 - eps_low) & (adv < 0))}
    if ref is not None and kl_coef:
        delta = ref - logp
        k3 = torch.exp(delta) - delta - 1.0
        stats["k3_capped"] = k3 > K3_MAX
        k3 = torch.clamp(k3, max=K3_MAX)
        loss = loss + kl_coef * k3
        stats["k3"] = k3
    stats["ratio"] = ratio
    return loss, stats


def gate_summary(rows: list[dict], pool: str = "not_perfect") -> dict:
    """Per split, from k sampled answers per request (rollouts.py --measure rows with a "split" field): requests,
    mean score, requests whose answers all scored 1, all 0, or differ ("mixed": GRPO can learn from them), and the
    pool: every request not perfect in all answers ("not_perfect"), or only the mixed ones ("mixed": the requests of
    middle difficulty, where the learning signal is largest (Online Difficulty Filtering, arXiv 2504.03380; LIMR,
    arXiv 2502.11886); a synthetic request that is never right may also have a wrong label)."""
    if pool not in ("not_perfect", "mixed"):
        raise ValueError(pool)
    by_split: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        score = r["score"]["score"] if isinstance(r["score"], dict) else r["score"]
        by_split[r.get("split") or "?"][r["id"]].append(float(score))
    out = {}
    for split, groups in sorted(by_split.items()):
        scores = [s for v in groups.values() for s in v]
        mixed = [i for i, v in groups.items() if max(v) - min(v) > 1e-9]
        out[split] = {"requests": len(groups), "answers": len(scores),
                      "mean": sum(scores) / len(scores) if scores else float("nan"),
                      "all_perfect": sum(1 for v in groups.values() if min(v) >= 1.0),
                      "all_zero": sum(1 for v in groups.values() if max(v) <= 0.0),
                      "mixed": len(mixed),
                      "pool": sorted(mixed) if pool == "mixed" else sorted(i for i, v in groups.items() if min(v) < 1.0)}
    return out
