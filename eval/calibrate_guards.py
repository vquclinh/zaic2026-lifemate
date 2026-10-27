"""Replays every gold call of a labelled split through the guard and reports which checks fire.
A hard check must never fire on a gold call; soft checks may (the model can insist). With --grounding the ground check
is on, fed with the reference transcripts (or the final-request N-best of an ASR cache, --asr-cache). With --snap,
gold values that name snapping would change are counted (each one is a call snapping would break).

    python eval/calibrate_guards.py --data /content/data/train --grounding
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr import GoldASR, transcribe_sample  # noqa: E402
from lifemate.guard import GuardConfig, calibrate  # noqa: E402
from lifemate.guard.grounding import Grounding  # noqa: E402
from lifemate.guard.snapping import Snapper  # noqa: E402
from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--grounding", action="store_true")
    parser.add_argument("--asr-cache", default=None, help="transcripts.jsonl of a run (default: reference text)")
    parser.add_argument("--nbest", type=int, default=3)
    parser.add_argument("--snap", action="store_true")
    parser.add_argument("--snap-ratio", type=float, default=0.85)
    args = parser.parse_args()
    split = Split.load(args.data)
    cache = {r["id"]: r for r in read_jsonl(args.asr_cache)} if args.asr_cache else {}
    samples = [s for s in split.samples if s["id"] in cache] if cache else split.samples

    def grounding_of(sample):
        if sample["id"] in cache:
            row = cache[sample["id"]]
            history = {int(k): v for k, v in row["history"].items()}
            return Grounding.from_sample(sample, history, row["final_nbest"][: args.nbest])
        t = transcribe_sample(GoldASR(sample), split, sample, nbest=1)
        return Grounding.from_sample(sample, t.history, t.final_nbest)

    result = calibrate(samples, Catalog.load(split.catalog_path), load_zaic_tools(split.split_dir, split.name),
                       GuardConfig(check_grounding=args.grounding), grounding_of if args.grounding else None,
                       (lambda s: Snapper.from_sample(s, args.snap_ratio)) if args.snap else None)
    print(f"{result['samples']} samples, {result['gold_calls']} gold calls, fired: {result['fired']}")
    for tag, examples in result["examples"].items():
        print(f"\n{tag} ({len(examples)})")
        for e in examples[:10]:
            print("  ", json.dumps(e, ensure_ascii=False)[:300])
    hard = {k: v for k, v in result["fired"].items() if k.startswith("hard:")}
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()
