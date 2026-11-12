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
Round 24b: --kinds args swaps free-text call arguments instead of item names (value_swap.ARG_FIELDS), and --drop,
--distract, --shuffle vary the rest of the request as make_synth does (unused apps dropped, apps of other groups
installed, app order shuffled). The defaults (names, 0, 0, 0) rebuild the round-24 draws identically.
--measure makes MEASURING sets instead (dev / unseen ids only, never a training pool): the new names come from the
measured requests' own states and arguments, minus every name of the training requests, so a policy is measured on
names it has never seen (about half the public test's state names are not in the training states).
Round 24d: --kinds none swaps nothing: the copies vary only the app state and the tool names (--drop, --distract,
--shuffle, the world, renumbered ids) and keep the source's transcripts, so requests the recogniser misheard (no
name can be swapped in a misheard 1-best) also get copies. A copy equal to its source or to an earlier copy is skipped.
Round 28: --real-half a|b makes TRAINING copies of the dev / unseen requests of one half of the two-half swap
(scripts/real_halves.py); a source outside that half stops the run. --pool-ids adds the names and arguments of
other (training) requests to the new values, since one half has few of its own.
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

from lifemate.io.dataset import read_jsonl, write_jsonl
from lifemate.synth.augment import (
    Base,
    Recipe,
    augment,
    distractor_pool,
    used_apps,
)
from lifemate.synth.split import write_split
from lifemate.synth.value_swap import plan_swaps, signature, swapped_copy, value_pool
from lifemate.synth.world import make_world
from lifemate.training.grpo import real_half_ids

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ("train_dev.txt", "train_dev_unseen.txt")


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def reference_row(sample: dict) -> dict:
    hist = {str(i): t.get("audio_text") or "" for i, t in enumerate(sample.get("history") or [])
            if t.get("role") == "user"}
    return {"id": sample["id"], "final_nbest": [sample.get("audio_text") or ""], "history": hist}


# kinds whose values are people's names: only these are mixed by novel_names (mixed places or titles make no sense)
PEOPLE = {("contacts", "contacts", "name"), ("chat_ott", "chats", "name"), ("banking", "beneficiaries", "name"),
          ("arg", "contacts.search", "query"), ("arg", "household_chores.assign", "assignee")}


def novel_names(values: list[str], known: set[str], mix: bool = True) -> list[str]:
    """Names of one kind that no training request has: the given ones not in `known`, two-word proper names made of
    the first word of one and the second word of another ("Cô Hạnh", "Anh Dũng" -> "Cô Dũng"), and those second words
    alone ("Dũng"). Only names whose two words are capitalised are mixed: mixed words of other phrases ("rau muống",
    "khám răng") would not make sense.

    >>> novel_names(["Cô Hạnh", "Anh Dũng", "Lan", "rau muống", "giá đỗ"], {"cô hạnh", "anh dũng", "lan", "dũng"})
    ['Anh Hạnh', 'Cô Dũng', 'Hạnh', 'giá đỗ', 'rau muống']
    """
    out = {v for v in values if v.lower() not in known}
    if not mix:
        return sorted(out)
    pairs = [v.split() for v in values if len(v.split()) == 2 and all(w[:1].isupper() for w in v.split())]
    firsts, seconds = sorted({a for a, _ in pairs}), sorted({b for _, b in pairs})
    out |= {f"{a} {b}" for a in firsts for b in seconds}
    out |= set(seconds)
    return sorted(v for v in out if v.lower() not in known)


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
    parser.add_argument("--kinds", choices=("names", "args", "both", "none"), default="names",
                        help="item names of the state, free-text call arguments, or both")
    parser.add_argument("--drop", type=float, default=0.0, help="chance to drop some unused apps")
    parser.add_argument("--distract", type=float, default=0.0, help="chance to install apps of other groups")
    parser.add_argument("--shuffle", type=float, default=0.0, help="chance to shuffle the installed apps")
    parser.add_argument("--pool-ids", default=None,
                        help="more requests (training ids) whose names and arguments join the new values: a small "
                             "source set has few names of its own to swap in")
    parser.add_argument("--real-half", choices=("a", "b"), default=None,
                        help="round 28: training copies of the dev / unseen requests of this half of the two-half swap")
    parser.add_argument("--measure", action="store_true",
                        help="a measuring set of dev / unseen requests with names unseen in training")
    args = parser.parse_args()
    assert not (args.measure and args.real_half), "--measure makes measuring sets, --real-half training copies"
    if bool(args.cache) == args.reference:
        parser.error("give --cache, or --reference for a dry run")

    ids = read_ids(args.ids)
    measured = set().union(*(read_ids(ROOT / "eval/splits" / n) for n in MEASURED))
    if args.measure:
        outside = sorted(set(ids) - measured)
        assert not outside, f"--measure takes dev / unseen requests only, e.g. {outside[:3]}"
        assert "grpo" not in args.prefix, "a measuring set must not look like a training pool"
    else:
        leaked = sorted((set(ids) & measured) - real_half_ids(args.real_half, ROOT / "eval/splits"))
        assert not leaked, f"dev / unseen requests are never training data, e.g. {leaked[:3]}"
    holdout = set(read_ids(args.holdout)) if args.holdout else set()
    more = [i for i in (read_ids(args.pool_ids) if args.pool_ids else []) if i not in set(ids)]
    assert not set(more) & measured, "--pool-ids takes training requests only"
    base = Base.load(args.base, ids + more)
    sources = [s for s in base.samples(ids) if not used_apps(s) & holdout]
    givers = sources + [s for s in base.samples(more) if not used_apps(s) & holdout]
    cache = {r["id"]: r for r in read_jsonl(args.cache)} if args.cache else \
        {s["id"]: reference_row(s) for s in sources}
    pool = value_pool((base.states[s["id"]] for s in givers), givers if args.kinds != "names" else ())
    if args.measure:
        fit = read_ids(ROOT / "eval/splits/train_fit_seen.txt")
        train = Base.load(args.base, fit)
        train_pool = value_pool((train.states[i] for i in fit if i in train.states), train.samples(fit))
        known = {v.lower() for vals in train_pool.values() for v in vals}
        pool = {k: novel_names(pool.get(k, []) + train_pool.get(k, []), known, k[:3] in PEOPLE)
                for k in set(pool) | set(train_pool)}
    apps_pool = distractor_pool(base, [s["id"] for s in sources], holdout) if args.distract else {}
    stats, new_rows = {}, []
    for w in [int(x) for x in args.worlds.split(",") if x.strip()]:
        world = make_world(base.catalog, w, args.rename_p)
        rng = random.Random(zlib.crc32(f"{args.seed}:{w}".encode()))
        recipe = Recipe(renumber=args.renumber, drop=args.drop, distract=args.distract, shuffle=args.shuffle)
        samples, states, rows, counts = [], {}, [], Counter()
        for source in sources:
            row = cache.get(source["id"])
            if row is None:
                counts["no transcript"] += 1
                continue
            done = {signature(source, base.states[source["id"]])} if args.kinds == "none" else set()
            for c in range(args.copies):
                if args.kinds == "none":
                    pairs, key = [], None
                else:
                    pairs = plan_swaps(source, base.states[source["id"]], row, pool, rng, args.max_swaps, args.kinds)
                    key = tuple(sorted(new for _, new in pairs))
                if args.kinds != "none" and (not pairs or key in done):
                    counts["no name to swap" if not pairs else "same swap again"] += 1
                    continue
                done.add(key)
                sample, state, tr = swapped_copy(source, base.states[source["id"]], row, pairs)
                tmp = f"{source['id']}#v{c}"
                sample["id"] = tmp
                base.states[tmp] = state
                new_id = f"{args.id_tag}{w:03d}{c}_{source['id']}"
                try:
                    out, out_state, info = augment(base, sample, world, rng, recipe, apps_pool, new_id, holdout)
                finally:
                    del base.states[tmp]
                if out is None:
                    counts[f"dropped: {info['dropped']}"] += 1
                    continue
                if args.kinds == "none":
                    key = signature(out, out_state)
                    if key in done:
                        counts["same copy again"] += 1
                        continue
                    done.add(key)
                out["source_id"] = source["id"]
                out["synth"] = dict(out.get("synth") or {}, swaps=len(pairs))
                if args.measure:  # measuring sets keep what was swapped (the checks read it)
                    out["synth"]["pairs"] = [list(x) for x in pairs]
                if pairs:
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
