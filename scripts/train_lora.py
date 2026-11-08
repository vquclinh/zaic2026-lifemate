"""LoRA fine-tuning of the agent model on trajectories (SFT, RSFT, verifier) or step-level preferences (DPO).

    # SFT on gold replays (and, later, synthetic and rollout data), one adapter
    python scripts/train_lora.py --model /content/models/Qwen3.5-4B --objective sft \
        --data runs/sft/gold_asr.jsonl runs/sft/gold_ref.jsonl:0.5 --out /content/adapters/executor_sft

    # DPO from that adapter on our own errors (scripts/build_preferences.py)
    python scripts/train_lora.py --model /content/models/Qwen3.5-4B --objective dpo \
        --init-adapter /content/adapters/executor_sft --data runs/pref/dpo.jsonl --out /content/adapters/executor_dpo

Sequences are built by the renderer the serving backend uses (llm/chat.py, --render must match llm.args.render;
incremental by default: one sequence per trajectory with a loss on every action). The loss covers the action tokens
and the end-of-turn token only, averaged over the target tokens of an accumulation group. Logits are computed only
at target positions (logits_to_keep), which keeps a 12k-token prompt within an A100's memory.

DPO (Rafailov et al., NeurIPS 2023): reference log-probabilities are those of the starting model (base or
--init-adapter), computed in a first pass; --sft-weight adds the chosen side's NLL (RPO, Pang et al., NeurIPS 2024).

Export: the adapter is saved with peft, then its weight names are renamed to the base checkpoint's names (Qwen3.5
checkpoints are multimodal: model.language_model.layers.N...; transformers loads the text model as model.layers.N),
so vLLM maps the adapter like the base weights. Every adapted module is checked to exist in the checkpoint.

Resume: with --resume-dir (on Drive in the notebooks), the adapter, optimizer state and step are saved there every
--save-every steps; a run started again with the same arguments loads them and skips the finished steps (the data
order is fixed by --seed, so it continues exactly where it stopped). The folder is removed once the run is done.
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

from lifemate.llm.chat import ChatRenderer  # noqa: E402
from lifemate.training.sequences import groups, pair_sequences, read_mixture, sft_sequences  # noqa: E402

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
GDN = ["in_proj_qkv", "in_proj_z", "out_proj"]  # Gated DeltaNet layers of Qwen3.5 (linear attention)


def target_regex(gdn: bool) -> str:
    parts = [r"self_attn\.(" + "|".join(ATTENTION) + ")", r"mlp\.(" + "|".join(MLP) + ")"]
    if gdn:
        parts.append(r"linear_attn\.(" + "|".join(GDN) + ")")
    return r".*\.layers\.\d+\.(" + "|".join(parts) + ")"


def base_weight_names(model_dir: Path) -> set[str]:
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        return set(json.loads(index.read_text())["weight_map"])
    from safetensors import safe_open
    names = set()
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as st:
            names |= set(st.keys())
    return names


def export_for_vllm(out: Path, model_dir: Path) -> dict:
    """Renames adapter weights to the base checkpoint's module names and lists adapted modules missing from it."""
    from safetensors.torch import load_file, save_file
    path = out / "adapter_model.safetensors"
    weights = load_file(str(path))
    base = base_weight_names(model_dir) if model_dir.is_dir() else set()
    nested = any(k.startswith("model.language_model.layers.") for k in base)
    renamed, missing = {}, set()
    for key, value in weights.items():
        new = key
        if nested and key.startswith("base_model.model.model.layers."):
            new = "base_model.model.model.language_model.layers." + key[len("base_model.model.model.layers."):]
        renamed[new] = value.contiguous()
        module = re.sub(r"\.lora_[AB]\.weight$", "", new)[len("base_model.model."):]
        if base and module + ".weight" not in base:
            missing.add(module)
    save_file(renamed, str(path), metadata={"format": "pt"})
    config_path = out / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["target_modules"] = sorted({re.sub(r"\.lora_[AB]\.weight$", "", k).rsplit(".", 1)[-1] for k in renamed})
    config["base_model_name_or_path"] = str(model_dir)
    config_path.write_text(json.dumps(config, indent=1))
    return {"tensors": len(renamed), "nested_names": nested, "missing_in_base": sorted(missing)[:5],
            "n_missing": len(missing)}


NESTED = r"^base_model\.model\.model\.language_model\.layers\."


def load_init_adapter(model, path: str, dropout: float | None = None):
    """The starting adapter of --init-adapter, trainable. An adapter this script saved carries the base checkpoint's
    weight names (export_for_vllm: model.language_model.layers.N), while transformers names the text model's modules
    model.layers.N; PEFT then loads none of the weights and only warns, so the run would start from a zero adapter.
    The names are mapped back, and every weight of the file must be in the model afterwards, or the run stops.
    `dropout` replaces the adapter's LoRA dropout (GRPO: 0, so the trained policy is the sampled one)."""
    import torch
    from peft import PeftConfig, PeftModel
    from safetensors import safe_open
    nested = any(".language_model.layers." in name for name, _ in model.named_modules())
    mapping = None if nested else {r"^model\.language_model\.layers\.": "model.layers."}
    config = None
    if dropout is not None:
        config = PeftConfig.from_pretrained(path)
        config.lora_dropout = dropout
    peft_model = PeftModel.from_pretrained(model, path, is_trainable=True, key_mapping=mapping, config=config)
    params = dict(peft_model.named_parameters())
    bad, n = [], 0
    with safe_open(str(Path(path) / "adapter_model.safetensors"), "pt") as f:
        for key in f.keys():
            n += 1
            name = key if nested else re.sub(NESTED, "base_model.model.model.layers.", key)
            name = re.sub(r"\.(lora_[AB])\.weight$", r".\1.default.weight", name)
            saved, live = f.get_tensor(key).float(), params.get(name)
            if live is None or live.shape != saved.shape or not torch.allclose(live.detach().float().cpu(), saved, rtol=1e-2, atol=1e-3):
                bad.append(key)
    if bad or not n:
        raise SystemExit(f"--init-adapter {path}: {len(bad)} of {n} weights did not load (e.g. {bad[:2]})")
    print(f"init adapter: all {n} weights loaded from {path}", flush=True)
    return peft_model


def micro_batches(group: list[int], items, budget: int) -> list[list[int]]:
    """The sequences of one optimizer step in micro-batches of at most `budget` padded tokens (longest first, so
    sequences of similar length share a batch and little is padded); budget 0 keeps one sequence per forward."""
    if budget <= 0:
        return [[i] for i in group]
    out, cur = [], []
    for i in sorted(group, key=lambda k: -len(items[k].ids)):
        longest = len(items[cur[0]].ids) if cur else len(items[i].ids)
        if cur and (len(cur) + 1) * longest > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


def batch_log_probs(model, torch, seqs, device, pad_id: int):
    """log_probs of several sequences in one forward pass. They are padded on the RIGHT and no attention mask is
    passed: every layer of the model is causal (full attention, the Gated DeltaNet recurrence and its short causal
    convolution), so a real token never sees the padding after it and its outputs equal those of the sequence alone.
    The language-model head is applied per sequence to its labelled positions only (a head over the whole batch would
    need batch x positions x vocabulary floats)."""
    longest = max(len(s.ids) for s in seqs)
    ids = torch.tensor([s.ids + [pad_id] * (longest - len(s.ids)) for s in seqs], device=device)
    hidden = model.get_base_model().model(input_ids=ids).last_hidden_state
    head = model.get_output_embeddings()
    out = []
    for r, s in enumerate(seqs):
        labels = torch.tensor(s.labels[1:], device=device)
        positions = torch.nonzero(labels != -100).squeeze(1)  # position t predicts token t+1
        logits = head(hidden[r, positions]).float()
        lp = torch.log_softmax(logits, dim=-1).gather(1, labels[positions][:, None]).squeeze(1)
        out.append((lp.sum(), int(positions.numel())))
    return out


def log_probs(model, torch, seq, device):
    """Sum of the log-probabilities of the labelled tokens of one sequence, and their count."""
    ids = torch.tensor([seq.ids], device=device)
    labels = torch.tensor(seq.labels[1:], device=device)
    positions = torch.nonzero(labels != -100).squeeze(1)  # position t predicts token t+1
    out = model(input_ids=ids, logits_to_keep=positions)
    logits = out.logits[0].float()
    targets = labels[positions]
    lp = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    return lp.sum(), int(targets.numel())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--objective", choices=["sft", "dpo"], default="sft")
    parser.add_argument("--data", nargs="+", required=True, help="JSONL files, each optionally file:weight")
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-adapter", default=None)
    parser.add_argument("--render", default="incremental", choices=["incremental", "template"])
    parser.add_argument("--chat-template", default=None)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--gdn", action="store_true", help="adapt the linear-attention projections as well")
    parser.add_argument("--lr", type=float, default=None, help="default 2e-4 (sft) or 2e-5 (dpo)")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--accum", type=int, default=16, help="sequences per optimizer step")
    parser.add_argument("--micro-tokens", type=int, default=0,
                        help="SFT: padded tokens per forward pass (several sequences at once; 0 = one sequence per "
                             "pass, as before). Same loss and optimizer steps; checked against the one-sequence "
                             "path on the first step")
    parser.add_argument("--warmup", type=float, default=0.03)
    parser.add_argument("--max-len", type=int, default=14336)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=None, help="first N rows only (smoke test)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--resume-dir", default=None, help="checkpoint folder to save to and resume from")
    parser.add_argument("--save-every", type=int, default=100, help="steps between resume checkpoints")
    parser.add_argument("--stop-after", type=int, default=None,
                        help="save a resume checkpoint at this step and exit (split a long run into sessions)")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    model_dir = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    template = Path(args.chat_template).read_text() if args.chat_template else None
    renderer = ChatRenderer(tokenizer, {"enable_thinking": False}, template, args.render)

    rows = read_mixture(args.data, args.seed)[: args.limit]
    t0 = time.monotonic()
    if args.objective == "sft":
        items = [s for row in rows for s in sft_sequences(renderer, row)]
        too_long = [s for s in items if len(s.ids) > args.max_len]
        items = [s for s in items if len(s.ids) <= args.max_len and s.n_targets]
        n_tokens = sum(len(s.ids) for s in items)
    else:
        items = [pair_sequences(renderer, row) for row in rows]
        too_long = [p for p in items if max(len(p[0].ids), len(p[1].ids)) > args.max_len]
        items = [p for p in items if max(len(p[0].ids), len(p[1].ids)) <= args.max_len]
        n_tokens = sum(len(p[0].ids) + len(p[1].ids) for p in items)
    print(f"{len(rows)} rows -> {len(items)} training items ({len(too_long)} over {args.max_len} tokens dropped), "
          f"{n_tokens / 1e6:.1f}M tokens per epoch, built in {time.monotonic() - t0:.0f}s", flush=True)
    assert items, "nothing to train on"

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=args.device)
    model.config.use_cache = False
    if args.init_adapter:
        model = load_init_adapter(model, args.init_adapter)
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                                 target_modules=target_regex(args.gdn), task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    device = next(model.parameters()).device

    reference = None
    if args.objective == "dpo":  # the starting model is the reference
        model.eval()
        reference = []
        with torch.no_grad():
            for chosen, rejected_seq in items:
                reference.append((log_probs(model, torch, chosen, device)[0].item(),
                                  log_probs(model, torch, rejected_seq, device)[0].item()))
        print(f"reference log-probabilities in {time.monotonic() - t0:.0f}s", flush=True)

    lr = args.lr or (2e-4 if args.objective == "sft" else 2e-5)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    indices = list(range(len(items)))
    n_epochs = math.ceil(args.epochs)
    per_epoch = math.ceil(len(indices) / args.accum)
    total = max(1, round(per_epoch * args.epochs))
    warmup = max(1, round(total * args.warmup))

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    step, history = 0, []
    resume = Path(args.resume_dir) if args.resume_dir else None
    if resume and (resume / "state.pt").is_file():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = torch.load(resume / "state.pt", map_location=device, weights_only=False)
        set_peft_model_state_dict(model, load_file(str(resume / "adapter" / "adapter_model.safetensors"), device=str(device)))
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        print(f"resumed from {resume} at step {step}/{total}", flush=True)
    start_step = step

    def save_resume():
        tmp = resume.with_name(resume.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp / "adapter")
        torch.save({"optimizer": optimizer.state_dict(), "step": step, "history": history}, tmp / "state.pt")
        shutil.rmtree(resume, ignore_errors=True)
        tmp.rename(resume)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else renderer.eos_ids()[0]
    if args.objective == "sft" and args.micro_tokens > 0:
        # the batched path must give the same log-probabilities as one sequence per pass, or it is not used
        model.eval()
        probe = sorted(range(len(items)), key=lambda k: len(items[k].ids))[: 4]
        with torch.no_grad():
            single = [log_probs(model, torch, items[i], device)[0].item() for i in probe]
            batched = [lp.item() for lp, _ in batch_log_probs(model, torch, [items[i] for i in probe], device, pad_id)]
        worst = max(abs(a - b) / max(1.0, abs(a)) for a, b in zip(single, batched))
        print(f"micro-batch check: relative difference {worst:.2e} over {len(probe)} sequences", flush=True)
        if worst > 2e-2:
            print("WARNING: batched log-probabilities differ; training one sequence per pass", flush=True)
            args.micro_tokens = 0
        model.train()

    model.train()
    seen, t_start, done = 0, time.monotonic(), 0
    for epoch in range(n_epochs):
        for group in groups(indices, args.accum, args.seed + epoch):
            if step >= total:
                break
            done += 1
            if done <= start_step:  # finished before the resume
                continue
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step)
            loss_sum, stats = 0.0, {}
            if args.objective == "sft":
                n_group = sum(items[i].n_targets for i in group)
                for batch in micro_batches(group, items, args.micro_tokens):
                    if len(batch) == 1:
                        lps = [log_probs(model, torch, items[batch[0]], device)]
                    else:
                        lps = batch_log_probs(model, torch, [items[i] for i in batch], device, pad_id)
                    loss = -sum(lp for lp, _ in lps) / n_group
                    loss.backward()
                    loss_sum += loss.item()
                    seen += sum(len(items[i].ids) for i in batch)
                stats = {"nll": loss_sum}
            else:
                margins, wins = [], 0
                for i in group:
                    chosen, rejected_seq = items[i]
                    lp_c, n_c = log_probs(model, torch, chosen, device)
                    lp_r, _ = log_probs(model, torch, rejected_seq, device)
                    ref_c, ref_r = reference[i]
                    margin = args.beta * ((lp_c - ref_c) - (lp_r - ref_r))
                    loss = -torch.nn.functional.logsigmoid(margin)
                    if args.sft_weight:
                        loss = loss + args.sft_weight * (-lp_c / n_c)
                    (loss / len(group)).backward()
                    loss_sum += loss.item() / len(group)
                    margins.append(margin.item())
                    wins += margin.item() > 0
                    seen += len(chosen.ids) + len(rejected_seq.ids)
                stats = {"loss": loss_sum, "margin": sum(margins) / len(margins), "accuracy": wins / len(group)}
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, **{k: round(v, 5) for k, v in stats.items()}})
            if resume and step < total and (step % args.save_every == 0 or step == args.stop_after):
                save_resume()
                if step == args.stop_after:
                    print(f"stopped at step {step}/{total}; run again to continue", flush=True)
                    return
            if step % 10 == 0 or step == total:
                rate = seen / (time.monotonic() - t_start)
                eta = (total - step) * (time.monotonic() - t_start) / (step - start_step)
                print(f"step {step}/{total} epoch {epoch} lr {lr_at(step - 1):.2e} "
                      + " ".join(f"{k} {v:.4f}" for k, v in stats.items())
                      + f" | {rate:.0f} tok/s, eta {eta / 60:.0f} min", flush=True)
        if epoch + 1 < n_epochs and step < total and done > start_step:
            model.save_pretrained(out / f"epoch{epoch + 1}")
            export_for_vllm(out / f"epoch{epoch + 1}", model_dir)

    model.save_pretrained(out)
    report = export_for_vllm(out, model_dir)
    info = {"objective": args.objective, "data": args.data, "rows": len(rows), "items": len(items),
            "dropped_too_long": len(too_long), "render": args.render, "rank": args.rank, "alpha": args.alpha,
            "gdn": args.gdn, "lr": lr, "epochs": args.epochs, "accum": args.accum, "steps": step,
            "init_adapter": args.init_adapter, "beta": args.beta, "sft_weight": args.sft_weight,
            "seconds": round(time.monotonic() - t0), "export": report, "history": history}
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    print("export:", report)
    if report["n_missing"]:
        print("WARNING: adapted modules not found in the base checkpoint; vLLM will not apply them")
    if resume:
        shutil.rmtree(resume, ignore_errors=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
