"""Value-swapped copies of the training requests for GRPO (round 24; lifemate/synth/value_swap.py).

    python scripts/make_value_swap.py --base /content/data/train --ids eval/splits/train_fit_seen.txt \
        --holdout eval/splits/holdout_apps.txt --cache runs/asr_cache/train_system_a_phowhisper_ft_bias10.jsonl \
        --worlds 0,401 --copies 2 --out /content/synth --prefix grpoval \
        --merged-cache runs/round24/train_and_grpoval_cache.jsonl

One split per world (<prefix>_wNN, world 0 keeps the names), each with its transcripts.jsonl: the source request's
cached transcripts with the same names swapped. --merged-cache writes the source cache followed by every new row, the
single --cache that scripts/rollouts.py reads. Every copy is replayed in the organisers' runtime (augment.py) and
dropped when a result differs. Only training requests: a dev source stops the run. --reference uses the reference
texts as 1-best transcripts (tests and dry runs without a cache).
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

from lifemate.io.dataset import read_jsonl, write_jsonl  # noqa: E402
from lifemate.synth.augment import Base, Recipe, augment, used_apps  # noqa: E402
from lifemate.synth.split import write_split  # noqa: E402
from lifemate.synth.value_swap import plan_swaps, swapped_copy, value_pool  # noqa: E402
from lifemate.synth.world import make_world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ("train_dev.txt", "train_dev_unseen.txt")


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def reference_row(sample: dict) -> dict:
    hist = {str(i): t.get("audio_text") or "" for i, t in enumerate(sample.get("history") or [])
            if t.get("role") == "user"}
    return {"id": sample["id"], "final_nbest": [sample.get("audio_text") or ""], "history": hist}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="labelled split folder (train)")
    parser.add_argument("--ids", required=True, help="source ids: training requests only (train_fit_seen)")
    parser.add_argument("--holdout", default=None)
    parser.add_argument("--cache", default=None, help="transcript cache of the source requests")
    parser.add_argument("--reference", action="store_true", help="reference texts as transcripts (no cache)")
    parser.add_argument("--worlds", default="0")
    parser.add_argument("--rename-p", type=float, default=0.6)
    parser.add_argument("--copies", type=int, default=2, help="copies of each source request per world")
    parser.add_argument("--max-swaps", type=int, default=3)
    parser.add_argument("--renumber", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prefix", default="grpoval")
    parser.add_argument("--id-tag", default="v", help="first letter of the new ids (sets made apart need other tags)")
    parser.add_argument("--merged-cache", default=None)
    parser.add_argument("--seed", type=int, default=2424)
    args = parser.parse_args()
    if bool(args.cache) == args.reference:
        parser.error("give --cache, or --reference for a dry run")

    ids = read_ids(args.ids)
    measured = set().union(*(read_ids(ROOT / "eval/splits" / n) for n in MEASURED))
    leaked = sorted(set(ids) & measured)
    assert not leaked, f"dev / unseen requests are never training data, e.g. {leaked[:3]}"
    holdout = set(read_ids(args.holdout)) if args.holdout else set()
    base = Base.load(args.base, ids)
    sources = [s for s in base.samples(ids) if not used_apps(s) & holdout]
    cache = {r["id"]: r for r in read_jsonl(args.cache)} if args.cache else \
        {s["id"]: reference_row(s) for s in sources}
    pool = value_pool(base.states[s["id"]] for s in sources)
    stats, new_rows = {}, []
    for w in [int(x) for x in args.worlds.split(",") if x.strip()]:
        world = make_world(base.catalog, w, args.rename_p)
        rng = random.Random(zlib.crc32(f"{args.seed}:{w}".encode()))
        recipe = Recipe(renumber=args.renumber, drop=0.0, distract=0.0, shuffle=0.0)
        samples, states, rows, counts = [], {}, [], Counter()
        for source in sources:
            row = cache.get(source["id"])
            if row is None:
                counts["no transcript"] += 1
                continue
            done = set()
            for c in range(args.copies):
                pairs = plan_swaps(source, base.states[source["id"]], row, pool, rng, args.max_swaps)
                key = tuple(sorted(new for _, new in pairs))
                if not pairs or key in done:
                    counts["no name to swap" if not pairs else "same swap again"] += 1
                    continue
                done.add(key)
                sample, state, tr = swapped_copy(source, base.states[source["id"]], row, pairs)
                tmp = f"{source['id']}#v{c}"
                sample["id"] = tmp
                base.states[tmp] = state
                new_id = f"{args.id_tag}{w:03d}{c}_{source['id']}"
                try:
                    out, out_state, info = augment(base, sample, world, rng, recipe, {}, new_id, holdout)
                finally:
                    del base.states[tmp]
                if out is None:
                    counts[f"dropped: {info['dropped']}"] += 1
                    continue
                out["source_id"] = source["id"]
                out["synth"] = dict(out.get("synth") or {}, swaps=len(pairs))
                out["synth"]["ops"] = [*out["synth"].get("ops", []), "value_swap"]
                counts["kept"] += 1
                counts[f"swaps {len(pairs)}"] += 1
                samples.append(out)
                states[new_id] = out_state
                rows.append({**{k: v for k, v in tr.items() if k != "id"}, "id": new_id})
        name = f"{args.prefix}_w{w:02d}"
        root = write_split(args.out, name, samples, states, world.catalog, args.base, base.split.name)
        write_jsonl(root / "transcripts.jsonl", rows)
        new_rows += rows
        stats[name] = dict(sorted(counts.items()), samples=len(samples),
                           sources=len({s["source_id"] for s in samples}))
        print(name, json.dumps(stats[name], ensure_ascii=False), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.prefix}_stats.json").write_text(json.dumps(stats, indent=1))
    if args.merged_cache:
        Path(args.merged_cache).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.merged_cache, list(cache.values()) + new_rows)
        print(json.dumps({"merged_cache": args.merged_cache, "rows": len(cache) + len(new_rows)}))


if __name__ == "__main__":
    main()
