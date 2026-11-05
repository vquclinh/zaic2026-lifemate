"""Weighted average of LoRA adapters of the same base model, as one LoRA adapter (round 7: sft2 + sft3).

A LoRA adapter i changes a weight by s_i * B_i @ A_i (s_i = lora_alpha / r, or lora_alpha / sqrt(r) with rsLoRA).
Averaging A and B separately would not average these changes (the product is not linear), so the adapters are
concatenated along the rank instead, the "cat" combination of peft's add_weighted_adapter:

    A = [A_1; A_2; ...]   (rows)        B = [w_1 s_1 B_1, w_2 s_2 B_2, ...]   (columns)
    B @ A = sum_i w_i s_i B_i @ A_i     (exact)

The new adapter has rank sum(r_i) and lora_alpha = rank (scaling 1, no rsLoRA), so the weighted sum is kept exactly.
A module adapted by only some of the adapters gets zero blocks for the others (every module has the same rank).
Weight averaging of models fine-tuned from the same start: model soups (Wortsman et al., ICML 2022) and WiSE-FT
(Wortsman et al., CVPR 2022); sft3 was trained from sft2 (notebook 05), so the two share their start.

    python scripts/soup_adapters.py --adapters runs/adapters/sft2 runs/adapters/sft3 --weights 0.5 0.5 \
        --out runs/adapters/soup50
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

LORA_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<part>[AB])\.weight$")


def scaling(config: dict) -> float:
    r, alpha = config["r"], config.get("lora_alpha", config["r"])
    return alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r


def check_config(path: Path, config: dict) -> None:
    if config.get("use_dora"):
        raise SystemExit(f"{path}: DoRA adapters cannot be combined this way")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise SystemExit(f"{path}: per-module rank or alpha patterns are not supported")


def split_weights(path: Path, weights: dict) -> dict[str, dict]:
    modules: dict[str, dict] = {}
    for key, value in weights.items():
        m = LORA_KEY.match(key)
        if m is None:
            raise SystemExit(f"{path}: weight {key} is not a LoRA A/B matrix (modules_to_save is not supported)")
        modules.setdefault(m["module"], {})[m["part"]] = value
    for module, parts in modules.items():
        if set(parts) != {"A", "B"}:
            raise SystemExit(f"{path}: {module} has only lora_{''.join(parts)}")
    return modules


def soup(adapters: list[Path], weights: list[float], out: Path) -> dict:
    import torch
    from safetensors.torch import load_file, save_file
    if len(adapters) != len(weights) or len(adapters) < 2:
        raise SystemExit("give at least two adapters and one weight per adapter")
    configs = [json.loads((a / "adapter_config.json").read_text()) for a in adapters]
    for a, c in zip(adapters, configs):
        check_config(a, c)
    bases = {Path(c.get("base_model_name_or_path") or "").name for c in configs}
    if len(bases) > 1:
        raise SystemExit(f"the adapters were trained on different base models: {sorted(bases)}")
    tensors = [split_weights(a, load_file(str(a / "adapter_model.safetensors"))) for a in adapters]
    ranks = [c["r"] for c in configs]
    rank = sum(ranks)
    out_weights, dtype = {}, next(iter(tensors[0].values()))["A"].dtype
    for module in sorted(set().union(*tensors)):
        shapes = {(t[module]["A"].shape[1], t[module]["B"].shape[0]) for t in tensors if module in t}
        if len(shapes) != 1:
            raise SystemExit(f"{module}: the adapters disagree on the module shape {sorted(shapes)}")
        (n_in, n_out), = shapes
        a_blocks, b_blocks = [], []
        for t, c, r, w in zip(tensors, configs, ranks, weights):
            if module in t:
                a_blocks.append(t[module]["A"].float())
                b_blocks.append(t[module]["B"].float() * (w * scaling(c)))
            else:
                a_blocks.append(torch.zeros(r, n_in))
                b_blocks.append(torch.zeros(n_out, r))
        out_weights[f"{module}.lora_A.weight"] = torch.cat(a_blocks, 0).to(dtype).contiguous()
        out_weights[f"{module}.lora_B.weight"] = torch.cat(b_blocks, 1).to(dtype).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(out_weights, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = dict(configs[0], r=rank, lora_alpha=rank, use_rslora=False, rank_pattern={}, alpha_pattern={},
                  target_modules=sorted({t for c in configs for t in c.get("target_modules") or []}))
    (out / "adapter_config.json").write_text(json.dumps(config, indent=1))
    for name in ("tokenizer_config.json", "chat_template.jinja"):  # kept when the first adapter has them
        if (adapters[0] / name).is_file():
            shutil.copy(adapters[0] / name, out / name)
    info = {"adapters": [str(a) for a in adapters], "weights": weights, "ranks": ranks, "rank": rank,
            "scalings": [scaling(c) for c in configs], "modules": len(out_weights) // 2}
    (out / "soup_info.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapters", nargs="+", required=True)
    parser.add_argument("--weights", nargs="+", type=float, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(soup([Path(a) for a in args.adapters], args.weights, Path(args.out))))


if __name__ == "__main__":
    main()
