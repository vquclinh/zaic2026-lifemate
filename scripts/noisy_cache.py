"""Recognition noise for synthetic requests that have no recording (synthetic data, step D): learns how the
recogniser errs on train_fit (lifemate/synth/noise.py) and writes a transcript cache for scenario splits, read by
build_sft.py --cache like a real one.

    python scripts/noisy_cache.py --cache runs/asr_cache/train_xfit.jsonl --base /content/data/train \
        --ids eval/splits/train_fit_seen.txt --split /content/synth/scen_public /content/synth/scen_invented \
        --out runs/asr_cache/scen_noisy.jsonl

The final request gets a synthetic N-best. History turns are the carrier's (a train_fit sample), so they get the
carrier's real cached transcripts; a history written with the request (round 4, synth.history == "authored") gets
synthetic noise like the request. The model is calibrated so the synthetic 1-best WER matches the real one on a
held-out fifth of train_fit, and the report (printed, and written next to --out) compares the two.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if os.environ.get("PYTHONHASHSEED") != "0":  # set order feeds the random draws: fix it so a split is the same in every session
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from lifemate.io.dataset import Split, user_turns  # noqa: E402
from lifemate.synth.noise import ErrorModel, calibrate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def pairs_of(samples, cache) -> tuple[list, list]:
    finals, history = [], []
    for s in samples:
        row = cache.get(s["id"])
        if row is None:
            continue
        turns = user_turns(s)
        finals.append((turns[-1].reference or "", row["final_nbest"] or [""]))
        for t in turns[:-1]:
            if str(t.index) in row["history"]:
                history.append((t.reference or "", [row["history"][str(t.index)]]))
    return finals, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, help="cross-fitted transcript cache of train")
    parser.add_argument("--base", required=True, help="train split folder")
    parser.add_argument("--ids", required=True, help="samples to learn from (train_fit or train_fit_seen)")
    parser.add_argument("--split", nargs="+", required=True, help="scenario split folders")
    parser.add_argument("--out", required=True)
    parser.add_argument("--nbest", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--final-text", default=None,
                        help="round 17: JSONL rows {id, text}; only these samples are written and their final request "
                             "is noised from `text` (the words a TTS voice read) instead of the sample's audio_text")
    args = parser.parse_args()
    final_text = None
    if args.final_text:
        final_text = {r["id"]: r["text"] for r in map(json.loads, filter(str.strip, Path(args.final_text).read_text(
            encoding="utf-8").splitlines()))}

    ids = read_ids(args.ids)
    dev = set(read_ids(ROOT / "eval/splits/train_dev.txt"))
    assert not dev & set(ids), "dev samples must not be learned from"
    cache = {r["id"]: r for r in map(json.loads, Path(args.cache).read_text(encoding="utf-8").splitlines())}
    base = Split.load(args.base)
    wanted = set(ids)
    samples = [s for s in base.samples if s["id"] in wanted]
    held = [s for s in samples if int(hashlib.sha1(s["id"].encode()).hexdigest(), 16) % 5 == 0]
    fit = [s for s in samples if s not in held]
    finals, history = pairs_of(fit, cache)
    held_finals, _ = pairs_of(held, cache)
    model = ErrorModel().fit(finals).fit(history, nbest_stats=False)
    report = {"fit_finals": len(finals), "fit_history": len(history), "held_out": len(held_finals),
              "held_out_check": calibrate(model, held_finals, args.seed, args.nbest)}
    scale = model.scale
    all_finals, all_history = pairs_of(samples, cache)
    model = ErrorModel(scale=scale).fit(all_finals).fit(all_history, nbest_stats=False)
    report.update(corpus_rate=round(model.rate, 4), cased=round(model.cased, 3), punct=round(model.punct, 3),
                  rare_ops=dict(model.rare_ops), chunk_words=len(model.chunks))

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = carried = 0
    tmp = out.with_name(out.name + ".partial")   # renamed when complete: an interrupted run leaves no file that looks done
    with tmp.open("w", encoding="utf-8") as f:
        for split_dir in args.split:
            split = Split.load(split_dir)
            for s in split.samples:
                if final_text is not None and s["id"] not in final_text:
                    continue
                # a history written with the request (round 4) is not the carrier's: it gets synthetic noise too
                authored = (s.get("synth") or {}).get("history") == "authored"
                carrier = None if authored else cache.get(s.get("carrier_id") or "")
                turns = user_turns(s)
                history = {}
                for t in turns[:-1]:
                    real = carrier and carrier["history"].get(str(t.index))
                    history[str(t.index)] = real if real is not None else model.corrupt(t.reference or "", rng)
                    carried += real is not None
                final = final_text[s["id"]] if final_text is not None else (turns[-1].reference or "")
                row = {"id": s["id"], "final_nbest": model.nbest(final, rng, args.nbest),
                       "history": history, "seconds": 0.0, "noise": "synthetic"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    report.update(samples=n, history_turns_from_carriers=carried)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    tmp.replace(out)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
