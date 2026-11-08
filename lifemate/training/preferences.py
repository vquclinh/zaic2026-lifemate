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

Round 5 (scripts/dpo_pairs.py) sorts the pairs by the error they correct (pair_kind): the decisions (ask or act, go on
or stop, the plan's mode) and the rest (another tool, other arguments, unparsable output). A pair at the plan step
gets the chosen plan's request on both sides (align_plan_request): the request tokens are then the same in both
sequences and cancel in the DPO margin, so the pair teaches the mode and the calls only and never pushes down the
model's own rewrite of what it heard.
"""
from __future__ import annotations

import hashlib
import json

from ..agent.actions import STOP, parse_action
from ..agent.plan import parse_plan, plan_text
from ..agent.verifier import verifier_messages
from ..io.catalog import ASK_TOOL
from ..scoring.matching import calls_match

# decisions first: the error type round 5 targets (about 40% of sft2's errors on dev and unseen-app dev)
DECISION_KINDS = ("should_ask", "should_not_ask", "should_stop", "stopped_early",
                  "plan_should_ask", "plan_should_not_ask", "plan_mode")
OTHER_KINDS = ("plan_calls", "wrong_tool", "wrong_args", "invalid")
PAIR_KINDS = DECISION_KINDS + OTHER_KINDS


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


def pair_kind(chosen: str, rejected: str) -> str:
    """The error a pair corrects (one of PAIR_KINDS), from the good action and the rollout's action at that step:

    - plan step: plan_should_ask (asked for nothing where the gold plan asks), plan_should_not_ask, plan_mode (act
      against none), plan_calls (same mode, other tools);
    - actions: should_ask (acted where gold asks), should_not_ask (asked where gold acts or stops), should_stop (one
      more call where gold ends), stopped_early (ended where gold calls), wrong_tool, wrong_args;
    - invalid: the rollout's output did not parse as an action (or as a plan at the plan step).
    """
    plan_c, plan_r = parse_plan(chosen), parse_plan(rejected)
    if plan_c is not None:
        if plan_r is None:
            return "invalid"
        if plan_c["mode"] == plan_r["mode"]:
            return "plan_calls"
        if plan_c["mode"] == "ask":
            return "plan_should_ask"
        if plan_r["mode"] == "ask":
            return "plan_should_not_ask"
        return "plan_mode"
    good, bad = parse_action(chosen), parse_action(rejected)
    if bad.kind == "invalid" or plan_r is not None:
        return "invalid"
    if good.name == ASK_TOOL and bad.name != ASK_TOOL:
        return "should_ask"
    if bad.name == ASK_TOOL and good.name != ASK_TOOL:
        return "should_not_ask"
    if good.kind == STOP and bad.kind != STOP:
        return "should_stop"
    if bad.kind == STOP and good.kind != STOP:
        return "stopped_early"
    if good.name != bad.name:
        return "wrong_tool"
    return "wrong_args"


def align_plan_request(chosen: str, rejected: str) -> str:
    """The rejected plan with the chosen plan's request (both plans), else `rejected` unchanged."""
    plan_c, plan_r = parse_plan(chosen), parse_plan(rejected)
    if plan_c is None or plan_r is None:
        return rejected
    return plan_text(plan_c["request"], plan_r["mode"], plan_r["calls"])


def select_pairs(rows: list[dict], max_per_sample: int = 2) -> tuple[list[dict], dict]:
    """Pairs for training from build_sets' DPO rows: each row gets its "kind" and an aligned plan request, exact
    duplicates are dropped, and each sample keeps at most `max_per_sample` pairs, decisions first (then in the order
    of PAIR_KINDS, then file order). Returns the kept rows and counts of what was left out."""
    order = {k: i for i, k in enumerate(PAIR_KINDS)}
    by_sample: dict[tuple, list[dict]] = {}
    dropped = {"duplicate": 0, "same_after_alignment": 0, "over_cap": 0}
    seen = set()
    for row in rows:
        rejected = align_plan_request(row["chosen"], row["rejected"])
        if rejected == row["chosen"]:
            dropped["same_after_alignment"] += 1
            continue
        key = (row["id"], context_key(row["messages"]), row["chosen"], rejected)
        if key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        new = dict(row, rejected=rejected, kind=pair_kind(row["chosen"], rejected))
        by_sample.setdefault((row["id"], row.get("transcripts")), []).append(new)
    kept = []
    for group in by_sample.values():
        group = sorted(group, key=lambda r: order[r["kind"]])  # stable: file order within a kind
        kept += group[:max_per_sample]
        dropped["over_cap"] += max(0, len(group) - max_per_sample)
    return kept, dropped
