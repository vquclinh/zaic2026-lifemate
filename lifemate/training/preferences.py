"""Training sets made from scored rollouts (scripts/rollouts.py) and gold replays (scripts/build_sft.py).

- RSFT (rejection-sampling fine-tuning; STaR, NeurIPS 2022; ReST-EM, TMLR 2024): rollouts that score 1, one per
  distinct call sequence of a sample, become SFT trajectories in the model's own wording.
- DPO pairs at the first wrong step (step-level preferences; Step-DPO, arXiv 2406.18629): a rollout that scores
  below 1 is walked step by step next to the good trajectories of the same sample (gold replay and perfect rollouts)
  while its context equals one of theirs. At the first step whose action matches none of the good actions for that
  context (calls compared as the scorer does: exact arguments, fuzzy free text), the pair is (that context, a good
  action, the rollout's action). Guard rejections and unparsable outputs count as steps, so they become negatives.
- Verifier rows (agent/verifier.py): the same contexts and actions, labelled "yes" for the good action and "no" for
  the rollout's, as SFT rows whose only target is the answer.

Contexts are compared with the plan's free "request" text left out (only its mode and calls), since the gold plan's
request is the reference transcript and a rollout writes its own.
"""
from __future__ import annotations

import hashlib
import json

from ..agent.actions import STOP, parse_action
from ..agent.plan import parse_plan
from ..agent.verifier import verifier_messages
from ..scoring.matching import calls_match


def _plan_key(text: str) -> str | None:
    plan = parse_plan(text)
    return None if plan is None else json.dumps([plan["mode"], plan["calls"]])


def _normalized(message: dict) -> dict:
    if message.get("role") == "assistant":
        key = _plan_key(message.get("content") or "") if '"request"' in (message.get("content") or "") else None
        if key is not None:
            return {"role": "assistant", "plan": key}
    return {"role": message.get("role"), "content": message.get("content")}


def context_key(messages: list[dict]) -> str:
    text = json.dumps([_normalized(m) for m in messages], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()


def assistant_indices(messages: list[dict]) -> list[int]:
    first = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))
    return [i for i in range(first, len(messages)) if messages[i].get("role") == "assistant"]


def same_action(a: str, b: str, fuzzy_of) -> bool:
    pa, pb = _plan_key(a), _plan_key(b)
    if pa is not None or pb is not None:
        return pa == pb
    x, y = parse_action(a), parse_action(b)
    if x.kind == "invalid" or y.kind == "invalid":
        return False
    if x.kind == STOP or y.kind == STOP:
        return x.kind == y.kind
    call_x = {"name": x.name, "arguments": x.arguments}
    call_y = {"name": y.name, "arguments": y.arguments}
    return calls_match(call_x, call_y, fuzzy_of(y.name))


def good_index(goods: list[dict]) -> dict[str, list[str]]:
    """context key -> good actions taken in that context (gold first)."""
    index: dict[str, list[str]] = {}
    for row in goods:
        messages = row["messages"]
        for i in row["targets"]:
            actions = index.setdefault(context_key(messages[:i]), [])
            text = messages[i]["content"]
            if text not in actions:
                actions.append(text)
    return index


def first_error(bad: dict, index: dict[str, list[str]], fuzzy_of):
    """(context messages, good action, bad action) at the first wrong step of `bad`, or None when the rollout leaves
    the good contexts before any wrong step (a harmless difference, such as other wording)."""
    messages = bad["messages"]
    for i in assistant_indices(messages):
        good = index.get(context_key(messages[:i]))
        if not good:
            return None
        action = messages[i]["content"]
        if any(same_action(action, g, fuzzy_of) for g in good):
            continue
        return messages[:i], good[0], action
    return None


def build_sets(gold_rows: list[dict], rollout_rows: list[dict], fuzzy_of, perfect: float = 1.0) -> dict:
    """{"rsft": [...], "dpo": [...], "verifier": [...], "stats": {...}}"""
    by_key: dict[tuple, dict] = {}
    for row in gold_rows:
        by_key.setdefault((row["id"], row["transcripts"]), {"gold": [], "rollouts": []})["gold"].append(row)
    for row in rollout_rows:
        by_key.setdefault((row["id"], row["transcripts"]), {"gold": [], "rollouts": []})["rollouts"].append(row)
    rsft, dpo, verifier = [], [], []
    stats = {"groups": len(by_key), "perfect": 0, "imperfect": 0, "pairs": 0, "left_good_contexts": 0}
    for (sid, source), group in by_key.items():
        good_rollouts = [r for r in group["rollouts"] if r["score"] >= perfect and r.get("complete", True)]
        bad_rollouts = [r for r in group["rollouts"] if r["score"] < perfect]
        stats["perfect"] += len(good_rollouts)
        stats["imperfect"] += len(bad_rollouts)
        seen = set()
        for r in good_rollouts:
            key = json.dumps(r.get("calls"), ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                rsft.append(dict(r, source="rsft"))
        index = good_index(group["gold"] + good_rollouts)
        pairs_here = set()
        for r in bad_rollouts:
            found = first_error(r, index, fuzzy_of)
            if found is None:
                stats["left_good_contexts"] += 1
                continue
            context, chosen, rejected = found
            key = (context_key(context), rejected)
            if key in pairs_here:
                continue
            pairs_here.add(key)
            dpo.append({"id": sid, "transcripts": source, "messages": context, "chosen": chosen,
                        "rejected": rejected, "rollout_score": r["score"]})
            for action, answer in ((chosen, "yes"), (rejected, "no")):
                messages = verifier_messages(context, action) + [{"role": "assistant", "content": answer}]
                verifier.append({"id": sid, "transcripts": source, "source": "verifier", "messages": messages,
                                 "targets": [len(messages) - 1], "label": answer})
    stats["pairs"] = len(dpo)
    stats["rsft"] = len(rsft)
    return {"rsft": rsft, "dpo": dpo, "verifier": verifier, "stats": stats}
