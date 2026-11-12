"""One GRPO update of the agent adapter from its own sampled rollouts (round 9; the method: lifemate/training/grpo.py).

    python scripts/grpo_train.py --model /content/models/Qwen3.5-4B --ref-adapter runs/adapters/soup70 \
        --policy-adapter runs/round9/it1/adapter --state runs/round9/it1/optimizer.pt \
        --rollouts runs/round9/it2/rollouts.jsonl --out runs/round9/it2

Steps, all in one process on one GPU:
1. rows: training rollouts only (no measurement row, every request from --allowed-ids: train_fit_seen and the ids
   of synthetic training splits built on its requests, so no dev, unseen-app or held-out-app request; --real-half
   lets in the measuring requests of one half of the two-half swap, round 28), groups with a score spread,
   advantage = score - group mean;
2. sequences: each answer is one token sequence rendered as the serving engine renders it (incremental mode), with
   the plan and the accepted actions as targets; an answer is left out when an action was rewritten by the agent
   or re-tokenises to other ids than the sampled ones (counted in train_info.json);
3. the model: base + the reference adapter (--ref-adapter, soup70), trainable, LoRA dropout 0; with --kl, the
   reference log-probabilities are computed now; then the policy adapter's weights (--policy-adapter, the adapter
   that sampled the rollouts) are copied in, every weight checked;
4. old log-probabilities: one pass without gradients before any update; they are also compared with the sampling
   engine's own log-probabilities of the same tokens, and the run stops when the two differ by more than
   --max-logprob-gap nats per token on average (the trainer would not be training the policy that sampled);
5. --minibatches optimizer steps over the answers (each answer once), clipped token-level loss (+ KL);
6. out/adapter (exported for vLLM), out/optimizer.pt (AdamW state, for the next iteration), out/train_info.json.
Everything is written to out.tmp and renamed to out at the end, so a folder named out is always complete.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lifemate.llm.chat import ChatRenderer  # noqa: E402
from lifemate.training.grpo import (allowed_ids, check_training_rows, decoded_actions, group_advantages,  # noqa: E402
                                    minibatches, read_rows, text_mismatch, token_loss, token_match)
from train_lora import NESTED, export_for_vllm, load_init_adapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build_items(renderer: ChatRenderer, rows: list[dict], max_len: int) -> tuple[list[dict], dict]:
    """Training items {ids, labels, advantage, actions: [(n trained tokens, n covered by the engine's log-prob,
    engine log-prob)]}, and the counts of answers left out."""
    eos = renderer.eos_ids()
    items, dropped = [], {}

    def drop(reason):
        dropped[reason] = dropped.get(reason, 0) + 1

    for row in rows:
        targets = sorted(row.get("targets") or [])
        if not targets:
            drop("no trained action")
            continue
        reason = text_mismatch(row)
        if reason:
            drop(reason)
            continue
        calls = decoded_actions(row)
        actions, ok = [], True
        for i in targets:
            action_ids = renderer.encode(row["messages"][i].get("content") or "")
            covered = token_match(calls[i].get("ids") or [], action_ids, eos)
            if covered is None:
                ok = False
                break
            actions.append((len(action_ids) + len(eos), covered, calls[i].get("logprob")))
        if not ok:
            drop("other tokenisation")
            continue
        ids, labels = renderer.training_ids(row["messages"][: targets[-1] + 1], targets)
        if len(ids) > max_len:
            drop(f"over {max_len} tokens")
            continue
        if sum(1 for x in labels if x != -100) != sum(a[0] for a in actions):
            raise SystemExit(f"{row['id']}: labelled tokens do not add up to the actions (renderer changed?)")
        items.append({"id": row["id"], "ids": ids, "labels": labels, "advantage": float(row["advantage"]),
                      "reward": float(row["reward"]), "actions": actions})
    return items, dropped


def token_logprobs(model, torch, item: dict, device, temperature: float, entropy: bool = False):
    """Log-probabilities of the labelled tokens of one sequence (position t predicts token t+1), and optionally the
    entropy of each of those next-token distributions."""
    ids = torch.tensor([item["ids"]], device=device)
    labels = torch.tensor(item["labels"][1:], device=device)
    positions = torch.nonzero(labels != -100).squeeze(1)
    out = model(input_ids=ids, logits_to_keep=positions)
    logp_all = torch.log_softmax(out.logits[0].float() / temperature, dim=-1)
    lp = logp_all.gather(1, labels[positions][:, None]).squeeze(1)
    ent = None
    if entropy:
        with torch.no_grad():
            ent = -(logp_all.exp() * logp_all).sum(-1)
    return lp, ent


def load_adapter_weights(model, torch, path: str) -> int:
    """Copies the weights of an adapter folder (exported or peft names) into the live adapter. Every weight of the
    file must land on a LoRA parameter of the model with the same shape, and every LoRA parameter must be set."""
    from safetensors.torch import load_file
    nested = any(".language_model.layers." in name for name, _ in model.named_modules())
    params = {n: p for n, p in model.named_parameters() if ".lora_" in n}
    weights = load_file(str(Path(path) / "adapter_model.safetensors"))
    bad, seen = [], set()
    with torch.no_grad():
        for key, value in weights.items():
            name = key if nested else re.sub(NESTED, "base_model.model.model.layers.", key)
            name = re.sub(r"\.(lora_[AB])\.weight$", r".\1.default.weight", name)
            live = params.get(name)
            if live is None or live.shape != value.shape:
                bad.append(key)
                continue
            live.copy_(value.to(device=live.device, dtype=live.dtype))
            seen.add(name)
    missing = sorted(set(params) - seen)
    if bad or missing:
        raise SystemExit(f"{path}: {len(bad)} weights did not fit the model (e.g. {bad[:2]}), {len(missing)} LoRA "
                         f"parameters not set (e.g. {missing[:2]})")
    return len(seen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref-adapter", required=True, help="the starting adapter (soup70): KL reference")
    parser.add_argument("--policy-adapter", default=None,
                        help="the adapter that sampled the rollouts (default: the reference, first iteration)")
    parser.add_argument("--state", default=None, help="optimizer.pt of the previous iteration")
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--allowed-ids", nargs="+", default=[str(ROOT / "eval/splits/train_fit_seen.txt")],
                        help="id files of the training requests (train_fit_seen; ids of synthetic training splits)")
    parser.add_argument("--real-half", choices=("a", "b", "all"), default=None,
                        help="round 28: the allowed ids may hold the measuring requests of this half of the two-half "
                             "swap (the result is measured on the other half only), or all of them (final fit)")
    parser.add_argument("--chat-template", default=None)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--warmup", type=int, default=4, help="optimizer steps of linear warm-up (over all iterations)")
    parser.add_argument("--minibatches", type=int, default=8, help="optimizer steps per iteration")
    parser.add_argument("--eps-low", type=float, default=0.2)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--kl", type=float, default=0.04, help="KL(policy || reference) coefficient, 0 = none")
    parser.add_argument("--temperature", type=float, default=1.0, help="the sampling temperature of the rollouts")
    parser.add_argument("--max-len", type=int, default=14336)
    parser.add_argument("--max-logprob-gap", type=float, default=0.5,
                        help="stop when trainer and sampler disagree by more than this (nats per token, mean)")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=None, help="first N trained answers only (smoke test)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    if (out / "train_info.json").is_file():
        raise SystemExit(f"{out} is already complete")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    info: dict = {"args": vars(args)}

    rows = read_rows(args.rollouts)
    check_training_rows(rows, allowed_ids(args.allowed_ids, ROOT / "eval/splits", args.real_half))
    kept, groups = group_advantages(rows)
    info["groups"] = groups
    print("groups:", json.dumps(groups), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    template = Path(args.chat_template).read_text() if args.chat_template else None
    renderer = ChatRenderer(tokenizer, {"enable_thinking": False}, template, "incremental")
    items, dropped = build_items(renderer, kept, args.max_len)
    items = items[: args.limit]
    info["left out"] = dropped
    n_tokens = sum(len(it["ids"]) for it in items)
    n_targets = sum(sum(1 for x in it["labels"] if x != -100) for it in items)
    print(f"{len(items)} answers to train on ({n_tokens / 1e6:.2f}M tokens, {n_targets} trained tokens); left out: "
          f"{json.dumps(dropped)}", flush=True)
    if not items:
        raise SystemExit("no answer to train on: every group scored the same (see groups above)")
    if dropped and sum(dropped.values()) > 0.1 * (len(items) + sum(dropped.values())):
        print("WARNING: more than 10% of the answers were left out", flush=True)

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=args.device)
    model.config.use_cache = False
    model = load_init_adapter(model, args.ref_adapter, dropout=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    device = next(model.parameters()).device
    same = args.policy_adapter is None or Path(args.policy_adapter).resolve() == Path(args.ref_adapter).resolve()

    def logprob_pass(label):
        t = time.monotonic()
        values = []
        with torch.no_grad():
            for k, it in enumerate(items):
                values.append(token_logprobs(model, torch, it, device, args.temperature)[0].float().cpu())
                if (k + 1) % 200 == 0:
                    print(f"{label} log-probabilities: {k + 1}/{len(items)}, {time.monotonic() - t:.0f}s", flush=True)
        print(f"{label} log-probabilities: {len(items)} answers in {time.monotonic() - t:.0f}s", flush=True)
        return values

    ref = None
    if args.kl and not same:
        ref = logprob_pass("reference")
    if not same:
        n = load_adapter_weights(model, torch, args.policy_adapter)
        print(f"policy adapter: {n} weights loaded from {args.policy_adapter}", flush=True)
    old = logprob_pass("old")
    if args.kl and same:
        ref = old

    # the trainer must run the policy that sampled: compare with the engine's log-probabilities of the same tokens
    gaps, counted = [], 0
    for it, lp in zip(items, old):
        start = 0
        for n_trained, n_covered, engine in it["actions"]:
            if engine is not None and n_covered:
                gaps.append((float(engine) - float(lp[start:start + n_covered].sum())) / n_covered)
                counted += n_covered
            start += n_trained
    if gaps:
        mean_gap = sum(gaps) / len(gaps)
        abs_gap = sorted(abs(g) for g in gaps)
        info["engine gap"] = {"actions": len(gaps), "tokens": counted, "mean": mean_gap,
                              "p50_abs": abs_gap[len(abs_gap) // 2], "p95_abs": abs_gap[int(0.95 * (len(abs_gap) - 1))],
                              "max_abs": abs_gap[-1]}
        print("engine - trainer log-probability per token (nats):", json.dumps(info["engine gap"]), flush=True)
        if abs(mean_gap) > args.max_logprob_gap:
            raise SystemExit(f"the trainer's policy differs from the sampling engine's (mean gap {mean_gap:.3f} nats per "
                             f"token): wrong adapter, model or renderer; nothing was trained")
    else:
        print("WARNING: the rollouts carry no engine log-probabilities; trainer and sampler not compared", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    step = 0
    if args.state:
        state = torch.load(args.state, map_location=device, weights_only=False)
        if state["names"] != names:
            raise SystemExit(f"{args.state}: the optimizer state belongs to other parameters")
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"optimizer state of step {step} loaded from {args.state}", flush=True)

    history = []
    parts = minibatches(len(items), args.minibatches, args.seed + step)
    for part in parts:
        lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
        for g in optimizer.param_groups:
            g["lr"] = lr
        n_mb = sum(len(old[i]) for i in part)
        sums = {"loss": 0.0, "pg": 0.0, "kl": 0.0, "kl_capped": 0, "clipped": 0.0, "ratio": 0.0, "ratio_max": 0.0,
                "entropy": 0.0, "old_kl": 0.0}
        for i in part:
            it = items[i]
            lp, ent = token_logprobs(model, torch, it, device, args.temperature, entropy=True)
            o = old[i].to(device)
            r = ref[i].to(device) if ref is not None else None
            loss_t, st = token_loss(torch, lp, o, it["advantage"], args.eps_low, args.eps_high, r, args.kl)
            loss = loss_t.sum() / n_mb
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss on {it['id']}; nothing was saved")
            loss.backward()
            with torch.no_grad():
                sums["loss"] += loss.item()
                pg = -torch.minimum(st["ratio"] * it["advantage"],
                                    torch.clamp(st["ratio"], 1 - args.eps_low, 1 + args.eps_high) * it["advantage"])
                sums["pg"] += pg.sum().item() / n_mb
                if "k3" in st:
                    sums["kl"] += st["k3"].sum().item() / n_mb
                    sums["kl_capped"] += int(st["k3_capped"].sum().item())  # tokens whose k3 was capped
                sums["clipped"] += st["clipped"].float().sum().item() / n_mb
                sums["ratio"] += st["ratio"].sum().item() / n_mb
                sums["ratio_max"] = max(sums["ratio_max"], st["ratio"].max().item())
                sums["entropy"] += ent.sum().item() / n_mb
                sums["old_kl"] += (o - lp.detach()).sum().item() / n_mb
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
        if not math.isfinite(grad_norm):
            raise SystemExit("non-finite gradient norm; nothing was saved")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        record = {"step": step, "lr": lr, "answers": len(part), "tokens": n_mb, "grad_norm": round(grad_norm, 4),
                  **{k: round(v, 6) for k, v in sums.items()}}
        history.append(record)
        print(" ".join(f"{k} {v}" for k, v in record.items()), flush=True)

    model.save_pretrained(tmp / "adapter")
    report = export_for_vllm(tmp / "adapter", Path(args.model))
    if report["n_missing"]:
        raise SystemExit(f"adapted modules missing in the base checkpoint: {report}")
    torch.save({"optimizer": optimizer.state_dict(), "step": step, "names": names}, tmp / "optimizer.pt")
    info.update({"answers": len(items), "tokens": n_tokens, "trained tokens": n_targets, "steps": step,
                 "history": history, "export": report, "seconds": round(time.monotonic() - t0),
                 "mean reward of trained answers": sum(it["reward"] for it in items) / len(items)})
    (tmp / "train_info.json").write_text(json.dumps(info, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"saved {out} ({info['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
