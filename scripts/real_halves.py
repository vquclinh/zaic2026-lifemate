"""Two halves of the real measuring requests (dev + unseen), for the two-half swap of round 28 (A3).

dev (232) and unseen (142) are the only real labelled requests no adapter was trained on. To learn from them and
still measure, they are cut into halves A and B: a GRPO run trains on the requests of one half and is measured on the
other, then the halves swap. Every request is thus answered once by a model that never trained on it.

The cut is stratified: inside each stratum (set, tier (ids from 500 on are the hard kinds), whether the gold ends in an
ask, app group of the first gold call) the requests are shuffled with --seed and dealt alternately, the half that
starts alternating from stratum to stratum, so the halves have the same make-up. Only the ids are written.

    python scripts/real_halves.py --data /content/data/train --out eval/splits            # writes real_half_{a,b}.txt
    python scripts/real_halves.py --data /content/data/train --out /tmp/x --scores runs/r24_dev runs/r24_unseen
        (also prints the base model's score on each half)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from grpo_pool import ends_in_ask, group_map, group_of, load_catalog  # noqa: E402
from real_gain import tier  # noqa: E402

from lifemate.io.dataset import Split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = {"dev": "train_dev.txt", "unseen": "train_dev_unseen.txt"}
HALVES = ("a", "b")


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def half_path(half: str, splits_dir=None) -> Path:
    assert half in HALVES, half
    return Path(splits_dir or ROOT / "eval/splits") / f"real_half_{half}.txt"


def strata(rows: list[dict]) -> dict[tuple, list[str]]:
    """rows: {"id", "set", "tier", "ask", "group"} -> ids per stratum, sorted."""
    out: dict[tuple, list[str]] = {}
    for r in rows:
        out.setdefault((r["set"], r["tier"], r["ask"], r["group"]), []).append(r["id"])
    return {k: sorted(v) for k, v in sorted(out.items())}


def deal(rows: list[dict], seed: int) -> tuple[list[str], list[str]]:
    """The two halves: each stratum shuffled and dealt alternately; the odd request of a stratum goes to the half
    that is smaller so far."""
    a, b = [], []
    for key, ids in strata(rows).items():
        random.Random(f"{seed}:{key}").shuffle(ids)
        for i in range(0, len(ids) - 1, 2):
            a.append(ids[i])
            b.append(ids[i + 1])
        if len(ids) % 2:
            (a if len(a) <= len(b) else b).append(ids[-1])
    return sorted(a), sorted(b)


def describe(rows: list[dict], half: list[str]) -> dict:
    by_id = {r["id"]: r for r in rows}
    c = Counter()
    for i in half:
        r = by_id[i]
        c[r["set"]] += 1
        c[r["tier"]] += 1
        c["ask"] += r["ask"]
    return dict(sorted(c.items()), requests=len(half))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="the labelled split folder (train)")
    parser.add_argument("--out", required=True, help="folder for real_half_a.txt and real_half_b.txt")
    parser.add_argument("--seed", type=int, default=29,
                        help="29: of the seeds 28 to 33, the cut on which it12 scores most alike on the two halves")
    parser.add_argument("--scores", nargs="*", default=[], help="run folders of a base model (dev, unseen): its score per half")
    args = parser.parse_args()
    split = Split.load(args.data)
    groups = group_map(load_catalog(split.catalog_path))
    set_of = {i: name for name, f in SETS.items() for i in read_ids(ROOT / "eval/splits" / f)}
    rows = []
    for s in split.samples:
        if s["id"] in set_of:
            gold = s["label"]["tool_calls"]
            rows.append({"id": s["id"], "set": set_of[s["id"]], "tier": tier(s["id"]), "ask": ends_in_ask(gold),
                         "group": group_of(gold, groups)})
    assert len(rows) == len(set_of), f"{len(set_of) - len(rows)} measuring requests are not in {args.data}"
    a, b = deal(rows, args.seed)
    assert not set(a) & set(b) and set(a) | set(b) == set(set_of)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in zip(HALVES, (a, b), strict=True):
        (out / f"real_half_{name}.txt").write_text("\n".join(ids) + "\n")
        print(name, json.dumps(describe(rows, ids)))
    if args.scores:
        score = {}
        for run in args.scores:
            for line in (Path(run) / "scores.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    score[json.loads(line)["id"]] = float(json.loads(line)["score"])
        for name, ids in zip(HALVES, (a, b), strict=True):
            hard = [i for i in ids if tier(i) == "hard"]
            print(f"{name}: base score {100 * sum(score[i] for i in ids) / len(ids):.2f}, hard tier "
                  f"{100 * sum(score[i] for i in hard) / max(1, len(hard)):.2f} ({len(hard)})")


if __name__ == "__main__":
    main()
