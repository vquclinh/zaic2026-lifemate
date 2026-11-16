"""Counts the parameters of a local checkpoint from its safetensors headers (no weights are loaded), optionally
leaving out tensors by name prefix, e.g. the vision encoder of a multimodal checkpoint that is served with
language_model_only. The competition limit is 6B parameters for the whole system.

    python scripts/param_count.py models/Qwen3.5-4B --exclude visual. model.visual. vision
    python scripts/param_count.py models/PhoWhisper-large-ft
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from math import prod
from pathlib import Path


def tensor_shapes(folder: Path) -> dict[str, list[int]]:
    shapes = {}
    for f in sorted(folder.glob("*.safetensors")):
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for name, info in header.items():
            if name != "__metadata__":
                shapes[name] = info["shape"]
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--exclude", nargs="*", default=[], help="name prefixes or substrings to leave out")
    args = parser.parse_args()
    shapes = tensor_shapes(Path(args.folder))
    if not shapes:
        raise SystemExit(f"no safetensors files in {args.folder}")
    kept, dropped, groups = 0, 0, Counter()
    for name, shape in shapes.items():
        n = prod(shape) if shape else 1
        if any(name.startswith(x) or x in name for x in args.exclude):
            dropped += n
            continue
        kept += n
        groups[".".join(name.split(".")[:2])] += n
    print(f"tensors: {len(shapes)}  counted: {kept:,} ({kept / 1e9:.3f}B)  excluded: {dropped:,} ({dropped / 1e9:.3f}B)")
    for g, n in groups.most_common(12):
        print(f"  {g:40s} {n / 1e6:10.1f}M")


if __name__ == "__main__":
    main()
