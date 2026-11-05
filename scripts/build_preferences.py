"""RSFT, DPO and verifier sets from scored rollouts and gold replays (training/preferences.py).

    python scripts/build_preferences.py --data /content/data/train --gold runs/sft/gold_asr.jsonl \
        --rollouts runs/rollouts/sft1.jsonl --out runs/pref/round1

writes <out>/rsft.jsonl, <out>/dpo.jsonl, <out>/verifier.jsonl and <out>/stats.json. The gold replays and the
rollouts must be built with the same config, transcripts and tokenizer, so that their contexts can be compared.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl, write_jsonl  # noqa: E402
from lifemate.training.preferences import build_sets  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="split folder (for the catalog's fuzzy parameters)")
    parser.add_argument("--gold", nargs="+", required=True)
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rollouts = [r for p in args.rollouts for r in read_jsonl(p)]
    if any(r.get("measure") for r in rollouts):  # rollouts.py --measure rows come from dev / unseen
        raise SystemExit("measurement rollouts (rollouts.py --measure) are never training data")
    catalog = Catalog.load(Split.load(args.data).catalog_path)
    gold = [r for p in args.gold for r in read_jsonl(p)]
    sets = build_sets(gold, rollouts, catalog.fuzzy_params)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("rsft", "dpo", "verifier"):
        write_jsonl(out / f"{name}.jsonl", sets[name])
    (out / "stats.json").write_text(json.dumps(sets["stats"], indent=1))
    print(json.dumps(sets["stats"], indent=1))


if __name__ == "__main__":
    main()
