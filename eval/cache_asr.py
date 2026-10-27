"""Runs only the speech recognition of a system over a split and writes its transcript cache (the same file that
run_eval.py writes and reads with --asr-cache). Round-2 review: the LLM is trained on what our own recogniser hears,
so the cache of every train sample is the input of the SFT data. The cache is rewritten every 50 samples and a rerun
resumes from it.

    python eval/cache_asr.py --data /content/data/train --config configs/system_a.yaml \
        --out /content/runs/asr_cache/train_phowhisper_large_bias10.jsonl --set asr.args.model=/content/models/PhoWhisper-large
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.config import load_config  # noqa: E402
from lifemate.io.dataset import Split  # noqa: E402
from lifemate.runtime.determinism import set_determinism  # noqa: E402
from lifemate.runtime.pipeline import run_asr  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config, args.set)
    set_determinism(config.runtime.seed, config.runtime.batch_invariant)
    split = Split.load(args.data)
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()] if args.ids else None
    samples = split.subset(ids) if ids else split.samples
    t0 = time.monotonic()
    cache = run_asr(config, split, samples, args.out)
    empty = sum(1 for t in cache.values() if not (t.final_nbest and t.final_nbest[0].strip()))
    print(f"{len(cache)} samples in {args.out} ({time.monotonic() - t0:.0f} s), empty final request: {empty}")


if __name__ == "__main__":
    main()
