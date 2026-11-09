"""Text corpus for synthetic speech (ASR round 15): one row per utterance to be read by a TTS voice.

    python scripts/make_tts_text.py --data /content/data/train --synth /content/synth/scen_public /content/synth/scen_invented \
        --synth-max 3000 --dense 12000 --out /content/runs/round15/tts_text.jsonl

Sources:
  --synth   scenario splits made by make_scenarios.py / make_synth.py on train_fit_seen carriers: their final requests
            (written by our templates, never recorded) and history turns (those copied from a carrier are train texts
            and get dropped)
  --dense   N requests from lifemate/synth/tts_requests.py, dense in amounts, numbers, times, dates, codes, names,
            brands and English words, with North / Central / South voices (Huế / Quảng words for central ones)

A row: {"id", "label" (the transcript to train on, written like the train references), "speak" (the same words as a
TTS model should read them, lifemate/synth/tts_text.speakable), "region" (north / central / south: picks the voice
prompt), "groups" (number, time, name, latin, dialect), "source"}.

Every label is then written the way the train references write (lifemate/synth/tts_style.py): the rates of digits per
unit, openings, closing particles, "!", "?" and "tui" are measured on the --ids references and on the candidates, and
the candidates are changed (number in words, opening or particle removed) so that their rates match; the report prints
references | before | after. The voice reads the changed label, so speech and label stay the same words.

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
from lifemate.io.dataset import Split, user_turns
from lifemate.synth.tts_requests import dense_request
from lifemate.synth.tts_style import Profile, plan, restyle
from lifemate.synth.tts_text import central, groups, region_of, speakable

ROOT = Path(__file__).resolve().parents[1]


def synth_texts(split_dir: str) -> list[str]:
    """Final requests and user history turns of a scenario split (history turns copied from a train carrier are
    dropped later with the other train texts)."""
    return [text for text, _ in synth_items(split_dir)]


def synth_items(split_dir: str) -> list[tuple[str, dict]]:
    """synth_texts with where each text comes from: {"split", "id", "turn"} (turn "final" or the history index)."""
    split = Split.load(split_dir)
    name = Path(split_dir).name
    out = []
    for s in split.samples:
        if s.get("audio_text"):
            out.append((s["audio_text"], {"split": name, "id": s["id"], "turn": "final"}))
        for i, turn in enumerate(s.get("history") or []):
            if turn.get("role") == "user" and turn.get("audio_text"):
                out.append((turn["audio_text"], {"split": name, "id": s["id"], "turn": i}))
    return out


def style_lines(*profiles: Profile) -> list[str]:
    """The style rates of the references and of the TTS labels before and after restyle, side by side."""
    def cols(f):
        return " | ".join(f(p) for p in profiles)
    pooled = profiles[0].pooled()
    lines = [f"  opening: {cols(lambda p: f'{p.openings / max(1, p.n):.1%}')}",
             f"  ends with '!': {cols(lambda p: f'{p.bangs / max(1, p.n):.1%}')}",
             f"  'tui': {cols(lambda p: f'{p.tui / max(1, p.n):.1%}')}",
             f"  questions with '?': {cols(lambda p: f'{p.marked / max(1, p.questions):.0%} of {p.questions / max(1, p.n):.0%}')}"]
    for k in ("nha", "nhé", "nghe", "nghen", "hỉ", "với"):
        lines.append(f"  closing '{k}': {cols(lambda p, k=k: f'{p.closings[k] / max(1, p.n):.1%}')}")
    for k in ("giờ", "phút", "tiếng", "tháng", "nghìn", "triệu", "độ", "phần trăm", "long", "ngày _", "tháng _", "số _", "tầng _"):
        lines.append(f"  digits share '{k}': {cols(lambda p, k=k: f'{p.digit_share(k, pooled):.0%} of {p.digits[k] + p.words[k]}')}")
    lines.append(f"  digits per text, any number: {cols(lambda p: f'{sum(p.digits.values()) / max(1, p.n):.2f}')}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="the train split (its texts are excluded)")
    parser.add_argument("--synth", nargs="*", default=[])
    parser.add_argument("--synth-max", type=int, default=0, help="keep at most this many rows per scenario split (0 = all)")
    parser.add_argument("--dense", type=int, default=20000)
    parser.add_argument("--central-share", type=float, default=0.3)
    parser.add_argument("--disfluent", type=float, default=0.04, help="share of dense requests with a disfluency")
    parser.add_argument("--ids", default=str(ROOT / "eval/splits/train_fit.txt"),
                        help="train ids whose references give the writing style to match (never dev)")
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--exclude", nargs="*", default=[], help="earlier tts_text files: their labels are not repeated")
    parser.add_argument("--id-prefix", default="tts", help="row ids <prefix>_<n> (a second file needs another prefix)")
    parser.add_argument("--origins", default=None,
                        help="also write <row id> -> {split, id, turn} of every scenario row (round 17: links a TTS "
                             "recording to its scenario sample; the rows and their order do not change)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train = Split.load(args.data)
    seen = {normalize(s.get("audio_text") or "") for s in train.samples}
    for s in train.samples:
        for turn in s.get("history") or []:
            if turn.get("audio_text"):
                seen.add(normalize(turn["audio_text"]))
    for path in args.exclude:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(normalize(json.loads(line)["label"]))
    ids = [x.strip() for x in Path(args.ids).read_text(encoding="utf-8").splitlines() if x.strip()]
    references = [t.reference.strip() for s in train.subset(ids) for t in user_turns(s) if t.reference]

    # 1. candidate requests (texts equal to a train text, or repeated, are dropped)
    cands, dropped, taken = [], Counter(), set()

    def take(label: str, region: str, source: str, origin: dict | None = None) -> bool:
        key = normalize(label)
        if not key or key in seen or key in taken:
            dropped[source] += 1
            return False
        taken.add(key)
        cands.append((label, region, source, origin))
        return True

    shares = [(1 - args.central_share) / 2, args.central_share, (1 - args.central_share) / 2]
    for d in args.synth:
        items = synth_items(d)
        rng.shuffle(items)   # the same permutation as the plain texts (shuffle only depends on the length)
        kept = 0
        for text, origin in items:
            if args.synth_max and kept >= args.synth_max:
                break
            region = region_of(text) or rng.choices(["north", "central", "south"], shares)[0]
            if region == "central":
                text = central(text, rng)
            kept += take(text, region, Path(d).name, origin)
    for _ in range(args.dense):
        label, region = dense_request(rng, args.central_share, args.disfluent)
        take(label, region, "dense")

    # 2. the writing of the train references: numbers in words or digits per unit, openings, closing particles, no "!"
    real, before = Profile.of(references), Profile.of(c[0] for c in cands)
    style = plan(real, before)
    rows, origins = [], []
    for label, region, source, origin in cands:
        label = restyle(label, region, rng, style)
        key = normalize(label)
        if not key or key in seen:
            dropped[source] += 1
            continue
        seen.add(key)
        rows.append({"label": label, "speak": speakable(label, region, rng), "region": region,
                     "groups": groups(label), "source": source})
        origins.append(origin)
    after = Profile.of(r["label"] for r in rows)
    order = list(range(len(rows)))
    rng.shuffle(order)  # every shard of notebook 13 gets the same mix (the same draws as shuffling the rows)
    rows, origins = [rows[k] for k in order], [origins[k] for k in order]
    for i, r in enumerate(rows):
        rows[i] = {"id": f"{args.id_prefix}_{i:06d}", **r}
    if args.origins:
        Path(args.origins).write_text("".join(json.dumps({"tts_id": r["id"], **o}, ensure_ascii=False) + "\n"
                                              for r, o in zip(rows, origins) if o), encoding="utf-8")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    g = Counter(x for r in rows for x in r["groups"])
    report = [f"{len(rows)} rows in {out}",
              "sources: " + ", ".join(f"{k} {v}" for k, v in Counter(r["source"] for r in rows).most_common()),
              "dropped (same text as train or an --exclude file, or repeated): " + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "none"),
              "regions: " + ", ".join(f"{k} {v}" for k, v in Counter(r["region"] for r in rows).most_common()),
              "groups: " + ", ".join(f"{k} {v} ({v / max(1, len(rows)):.0%})" for k, v in g.most_common()),
              f"words: {sum(len(r['label'].split()) for r in rows)}",
              f"style (train references {len(references)} | TTS before | TTS after):"]
    report += style_lines(real, before, after)
    out.with_suffix(".report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    for r in rows[:: max(1, len(rows) // 8)][:8]:
        print(f"  [{r['region']}] {r['label']}\n      > {r['speak']}")


if __name__ == "__main__":
    main()
