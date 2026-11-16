"""Writes the configuration the Docker image runs: the chosen recogniser config (runs/asr_choice/system_a_asr.yaml)
with the model folders of the image and the kept LoRA adapters baked in, so the image needs no --set flags.

    python scripts/make_final_config.py --base runs/asr_choice/system_a_asr.yaml --root /code/saved_models \
        --llm Qwen3.5-4B --asr PhoWhisper-large-ft --adapter adapters/grpo10_it12 --out configs/system_final.yaml

One adapter serves the plan and the actions (as every submission so far). Several adapters (--adapter given more
than once) vote per step as an ensemble, the first one also plans (agent.candidates = the number of adapters).
--rank-from points at local copies of the adapters when --root is the image's path and the folders are not there yet.
Extra KEY=VALUE pairs (--set) are applied last, the same way as `predict --set`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.config import apply_overrides, load_config  # noqa: E402

RANKS = (64, 128, 256, 320, 512)  # the LoRA ranks vLLM serves


def lora_rank(folder: Path) -> int:
    rank = int(json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))["r"])
    fit = [r for r in RANKS if r >= rank]
    if not fit:
        raise ValueError(f"{folder}: rank {rank} is above every rank vLLM serves {RANKS}")
    return fit[0]


def final_config(base: dict, root: str, llm: str, asr: str, adapters: list[str], ranks: list[int],
                 overrides: list[str] | None = None) -> dict:
    out = apply_overrides(base, [f"asr.args.model={root}/{asr}", f"llm.args.model={root}/{llm}"])
    if adapters:
        names = ["executor"] if len(adapters) == 1 else [f"m{i}" for i in range(len(adapters))]
        llm_args = out.setdefault("llm", {}).setdefault("args", {})
        llm_args["adapters"] = {n: f"{root}/{a}" for n, a in zip(names, adapters)}
        llm_args["roles"] = {"executor": names[0] if len(names) == 1 else names, "plan": names[0]}
        llm_args["max_lora_rank"] = max(ranks)
        if len(adapters) > 1:
            out.setdefault("agent", {})["candidates"] = len(adapters)
    return apply_overrides(out, overrides)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base", required=True, help="the recogniser config the submissions ran with")
    p.add_argument("--root", default="/code/saved_models", help="folder of the models inside the image")
    p.add_argument("--llm", default="Qwen3.5-4B")
    p.add_argument("--asr", default="PhoWhisper-large-ft")
    p.add_argument("--adapter", action="append", default=[], help="adapter folder relative to --root")
    p.add_argument("--rank-from", default=None, help="local folder that holds the adapters (default: --root)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    base = yaml.safe_load(Path(args.base).read_text(encoding="utf-8")) or {}
    local = Path(args.rank_from or args.root)
    ranks = [lora_rank(local / a) for a in args.adapter]
    cfg = final_config(base, args.root.rstrip("/"), args.llm, args.asr, args.adapter, ranks, args.set)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    load_config(args.out)  # every key is one the system knows
    print(f"wrote {args.out}: asr {cfg['asr']['args']['model']}, llm {cfg['llm']['args']['model']}, "
          f"adapters {cfg['llm']['args'].get('adapters', {})}, rules {len(load_config(args.out).agent.rules)}")


if __name__ == "__main__":
    main()
