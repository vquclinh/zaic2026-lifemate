"""Synthetic splits from the labelled train split (step A: renamed worlds, renumbered IDs, distractor apps,
uninstalled-app negatives; lifemate/synth). One split per world, every sample checked by a replay in the
organisers' runtime.

    python scripts/make_synth.py --base /content/data/train --ids eval/splits/train_fit_seen.txt \
        --holdout eval/splits/holdout_apps.txt --worlds 0-15 --out /content/synth \
        --cache runs/asr_cache/train_system_a_phowhisper_ft_bias10.jsonl

writes /content/synth/synth_w00 ... synth_w15 and /content/synth/synth_stats.json. World 0 keeps the names. With
--eval the source ids may be dev ids and the splits are named evalsynth_wNN: they measure robustness to renamed
apps and are never trained on (build_sft refuses samples whose source is a dev sample).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if os.environ.get("PYTHONHASHSEED") != "0":  # set order feeds the random draws: fix it so a split is the same in every session
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from lifemate.io.dataset import read_jsonl  # noqa: E402
from lifemate.synth.augment import Base, Recipe, augment, distractor_pool, used_apps  # noqa: E402
from lifemate.synth.split import write_split  # noqa: E402
from lifemate.synth.world import make_world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def parse_range(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="labelled split folder (train)")
    parser.add_argument("--ids", default=None, help="source sample ids (all samples of --base when left out)")
    parser.add_argument("--holdout", default=None, help="file of held-out app names (uninstalled everywhere)")
    parser.add_argument("--worlds", default="0-15")
    parser.add_argument("--copies", type=int, default=1, help="copies of each source sample per world")
    parser.add_argument("--negatives", type=float, default=0.06,
                        help="uninstalled-app negatives per world, as a fraction of the source samples")
    parser.add_argument("--rename-p", type=float, default=0.6)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--cache", nargs="*", default=[], help="transcript caches of the source split")
    parser.add_argument("--eval", action="store_true", help="evaluation splits (dev sources allowed)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ids = read_ids(args.ids) if args.ids else None
    dev = set(read_ids(ROOT / "eval/splits/train_dev.txt"))
    prefix = args.prefix or ("evalsynth" if args.eval else "synth")
    holdout = set(read_ids(args.holdout)) if args.holdout else set()
    base = Base.load(args.base, ids)
    sources = [s for s in base.samples(ids) if not used_apps(s) & holdout]
    if not args.eval:
        leaked = [s["id"] for s in sources if {s["id"], s.get("source_id"), s.get("carrier_id")} & dev]
        assert not leaked, f"dev samples must not be used for training data (use --eval), e.g. {leaked[:3]}"
    pool = distractor_pool(base, [s["id"] for s in sources], holdout)
    caches = [{r["id"]: {k: v for k, v in r.items() if k != "id"} for r in read_jsonl(p)} for p in args.cache]
    stats = {}
    for w in parse_range(args.worlds):
        world = make_world(base.catalog, w, args.rename_p)
        rng = random.Random(zlib.crc32(f"{args.seed}:{w}".encode()))
        samples, states, counts = [], {}, Counter()
        jobs = [(s, c, Recipe()) for s in sources for c in range(args.copies)]
        negatives = [s for s in sources if s["label"]["tool_calls"]]
        rng.shuffle(negatives)
        jobs += [(s, 0, Recipe(negative=True)) for s in negatives]
        wanted = round(args.negatives * len(sources))
        for source, copy_index, recipe in jobs:
            if recipe.negative and counts["negative"] >= wanted:
                break
            tag = "n" if recipe.negative else str(copy_index)
            new_id = f"w{w:02d}{tag}_{source['id']}"
            sample, state, info = augment(base, source, world, rng, recipe, pool, new_id, holdout)
            if sample is None:
                if not recipe.negative:
                    counts[f"dropped: {info['dropped']}"] += 1
                continue
            counts["negative" if recipe.negative else "kept"] += 1
            for op in info["ops"]:
                counts[f"op {op}"] += 1
            samples.append(sample)
            states[new_id] = state
        name = f"{prefix}_w{w:02d}"
        write_split(args.out, name, samples, states, world.catalog, args.base, base.split.name, caches=caches)
        renamed = sum(a != b for a, b in world.tool_map.items())
        stats[name] = dict(sorted(counts.items()), samples=len(samples), renamed_tools=renamed)
        print(name, json.dumps(stats[name], ensure_ascii=False))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{prefix}_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
