"""Text corpus for synthetic speech (ASR round 15): one row per utterance to be read by a TTS voice.

    python scripts/make_tts_text.py --data /content/data/train --synth /content/synth/scen_public /content/synth/scen_invented \
        --dense 20000 --out /content/runs/round15/tts_text.jsonl

Sources:
  --synth   scenario splits made by make_scenarios.py / make_synth.py on train_fit_seen carriers: their final requests
            (written by our templates, never recorded) and history turns (those copied from a carrier are train texts
            and get dropped)
  --dense   N requests from lifemate/synth/tts_requests.py, dense in amounts, numbers, times, dates, codes, names,
            brands and English words, with North / Central / South voices (Huế / Quảng words for central ones)

A row: {"id", "label" (the transcript to train on, written like the train references), "speak" (the same words as a
TTS model should read them, lifemate/synth/tts_text.speakable), "region" (north / central / south: picks the voice
prompt), "groups" (number, time, name, latin, dialect), "source"}.

Rows whose label equals a train request (normalised) are dropped: train already has their real recording, and no
text of the dev or unseen ids can enter ASR training. The report (printed, and next to --out) gives the counts per
source, region and group.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.normalize import normalize
from lifemate.io.dataset import Split
from lifemate.synth.tts_requests import dense_request
from lifemate.synth.tts_text import central, groups, region_of, speakable


def synth_texts(split_dir: str) -> list[str]:
    """Final requests and user history turns of a scenario split (history turns copied from a train carrier are
    dropped later with the other train texts)."""
    split = Split.load(split_dir)
    out = []
    for s in split.samples:
        if s.get("audio_text"):
            out.append(s["audio_text"])
        for turn in s.get("history") or []:
            if turn.get("role") == "user" and turn.get("audio_text"):
                out.append(turn["audio_text"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="the train split (its texts are excluded)")
    parser.add_argument("--synth", nargs="*", default=[])
    parser.add_argument("--synth-max", type=int, default=0, help="at most this many rows per scenario split (0 = all)")
    parser.add_argument("--dense", type=int, default=20000)
    parser.add_argument("--central-share", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen = {normalize(s.get("audio_text") or "") for s in Split.load(args.data).samples}
    for s in Split.load(args.data).samples:
        for turn in s.get("history") or []:
            if turn.get("audio_text"):
                seen.add(normalize(turn["audio_text"]))
    rows, dropped = [], Counter()

    def add(label: str, region: str, source: str) -> None:
        key = normalize(label)
        if not key or key in seen:
            dropped[source] += 1
            return
        seen.add(key)
        rows.append({"id": f"tts_{len(rows):06d}", "label": label, "speak": speakable(label, region, rng),
                     "region": region, "groups": groups(label), "source": source})

    shares = [(1 - args.central_share) / 2, args.central_share, (1 - args.central_share) / 2]
    for d in args.synth:
        texts = synth_texts(d)
        rng.shuffle(texts)
        for text in texts[:args.synth_max or None]:
            region = region_of(text) or rng.choices(["north", "central", "south"], shares)[0]
            if region == "central":
                text = central(text, rng)
            add(text, region, Path(d).name)
    for _ in range(args.dense):
        label, region = dense_request(rng, args.central_share)
        add(label, region, "dense")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    g = Counter(x for r in rows for x in r["groups"])
    report = [f"{len(rows)} rows in {out}",
              "sources: " + ", ".join(f"{k} {v}" for k, v in Counter(r["source"] for r in rows).most_common()),
              "dropped (same text as train, or repeated): " + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "none"),
              "regions: " + ", ".join(f"{k} {v}" for k, v in Counter(r["region"] for r in rows).most_common()),
              "groups: " + ", ".join(f"{k} {v} ({v / max(1, len(rows)):.0%})" for k, v in g.most_common()),
              f"words: {sum(len(r['label'].split()) for r in rows)}"]
    out.with_suffix(".report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    for r in rows[:: max(1, len(rows) // 8)][:8]:
        print(f"  [{r['region']}] {r['label']}\n      > {r['speak']}")


if __name__ == "__main__":
    main()
