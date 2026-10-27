"""Command line entry point used by the Docker image and the notebooks.

    python -m lifemate.runtime.predict --data /data --out /result/submission.jsonl --config configs/system_a.yaml
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..config import load_config
from .determinism import set_determinism
from .pipeline import run_split


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="LifeMate inference: audio requests -> submission.jsonl")
    parser.add_argument("--data", required=True, help="split folder (contains <split>.jsonl, audio/, zaic_tools/)")
    parser.add_argument("--out", default="result/submission.jsonl")
    parser.add_argument("--config", default="configs/system_a.yaml")
    parser.add_argument("--ids", default=None, help="file with one sample id per line (default: all samples)")
    parser.add_argument("--asr-cache", default=None, help="JSONL cache of transcripts (reused when present)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config, args.set)
    set_determinism(config.runtime.seed, config.runtime.batch_invariant)
    ids = None
    if args.ids:
        ids = [x.strip() for x in Path(args.ids).read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = run_split(config, args.data, args.out, ids, args.asr_cache)
    logging.getLogger("lifemate").info("wrote %d lines to %s", len(lines), args.out)


if __name__ == "__main__":
    main()
