"""Replays every gold call of a labelled split through the guard and reports which checks fire.
A hard check must never fire on a gold call; soft checks may (the model can insist).

    python eval/calibrate_guards.py --data /content/data/train
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.guard import calibrate  # noqa: E402
from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.io.dataset import Split  # noqa: E402
from lifemate.io.zaic import load_zaic_tools  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    split = Split.load(args.data)
    result = calibrate(split.samples, Catalog.load(split.catalog_path), load_zaic_tools(split.split_dir, split.name))
    print(f"{result['samples']} samples, {result['gold_calls']} gold calls, fired: {result['fired']}")
    for tag, examples in result["examples"].items():
        print(f"\n{tag} ({len(examples)})")
        for e in examples[:10]:
            print("  ", json.dumps(e, ensure_ascii=False)[:300])
    hard = {k: v for k, v in result["fired"].items() if k.startswith("hard:")}
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()
