"""Writes a copy of a safetensors checkpoint without the tensors the system never runs (round 35).

Qwen3.5-4B ships a vision tower (model.visual.*, 0.33B) and a multi-token-prediction head (mtp.*, 0.12B). The system
serves the model with language_model_only (vLLM skips the tower) and without speculative decoding (vLLM's Qwen3.5
loader drops mtp.* weights), so neither is ever loaded. Counted with them, the system has about 6.29B parameters, over
the 6B limit; without them 5.83B. The copy in the Docker image leaves them out, so any count of the image's files
stays under the limit. Every other file (config, tokenizer, processor) is copied as it is.

    python scripts/strip_model.py --src models/Qwen3.5-4B --dst models/Qwen3.5-4B-text
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

DROP = ("model.visual.", "visual.", "mtp.")
INDEX = "model.safetensors.index.json"
DONE = ".strip_complete"


def dropped(name: str, prefixes=DROP) -> bool:
    return any(name.startswith(p) for p in prefixes)


def strip(src: Path, dst: Path, prefixes=DROP) -> dict:
    """Copies `src` to `dst` without the tensors whose names start with one of `prefixes`."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors files in {src}")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / DONE).unlink(missing_ok=True)
    for f in src.iterdir():
        if f.suffix == ".safetensors" or f.name in (INDEX, DONE, ".download_complete"):
            continue
        if f.is_dir():
            shutil.copytree(f, dst / f.name, dirs_exist_ok=True)
        else:
            shutil.copy2(f, dst / f.name)
    weight_map, size, kept, left_out = {}, 0, 0, 0
    for shard in shards:
        with safe_open(str(shard), framework="pt") as fh:
            meta = fh.metadata() or {}
            tensors = {}
            for name in fh.keys():
                if dropped(name, prefixes):
                    left_out += _numel(fh.get_slice(name).get_shape())
                    continue
                tensors[name] = fh.get_tensor(name)
        if tensors:
            save_file(tensors, str(dst / shard.name), metadata={"format": "pt", **meta})
            for name, t in tensors.items():
                weight_map[name] = shard.name
                size += t.numel() * t.element_size()
                kept += t.numel()
    (dst / INDEX).write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": dict(sorted(weight_map.items()))},
                                        indent=2) + "\n", encoding="utf-8")
    (dst / DONE).write_text(json.dumps({"kept": kept, "dropped": left_out, "prefixes": list(prefixes)}) + "\n")
    return {"kept": kept, "dropped": left_out, "tensors": len(weight_map)}


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--drop", nargs="*", default=list(DROP), help="name prefixes to leave out")
    args = p.parse_args(argv)
    out = strip(Path(args.src), Path(args.dst), tuple(args.drop))
    print(f"kept {out['kept']:,} parameters in {out['tensors']} tensors; left out {out['dropped']:,}")


if __name__ == "__main__":
    main()
