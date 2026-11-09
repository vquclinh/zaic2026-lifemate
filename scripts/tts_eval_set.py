"""Round 17, step 2.0 (CPU): a measuring set of scenario requests whose final request was read aloud by the round-15
TTS voices, with their recordings.

    python scripts/tts_eval_set.py --tts-text runs/round17/tts/tts_text.jsonl --origins runs/round17/tts/origins.jsonl \
        --synth /content/synth15 --splits tts_public_15 tts_invented_15 --shards runs/round15/tts/shard_*.tar \
        --n 200 --out runs/round17/tts_eval

`--origins` comes from scripts/make_tts_text.py --origins, run again on the round-15 scenario splits (same seeds): it
links a TTS row to {split, sample id, turn}. Only rows of a FINAL request are used (history turns keep the carrier's
real transcripts, as in scripts/noisy_cache.py). Per split, --n random samples (seed 17) whose recording exists in the
shards (a failed reading was left out by scripts/tts_synth.py) are kept.

Writes in --out: clips/<tts id>.wav (or in --clips-dir), <split>_ids.txt, final_text.jsonl ({"id", "split", "tts_id", "text" = the words
the voice read, "audio_text" = the scenario text, "clip"}), report.md.
"""
from __future__ import annotations

import argparse
import json
import random
import tarfile
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-text", required=True)
    parser.add_argument("--origins", required=True)
    parser.add_argument("--synth", required=True, help="folder of the regenerated scenario splits")
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--shards", nargs="+", required=True, help="round-15 TTS shards (tar files)")
    parser.add_argument("--n", type=int, default=200, help="requests per split (0: every recorded final request)")
    parser.add_argument("--exclude", nargs="*", default=[], help="id files whose samples are left out (the measuring "
                        "set, when the training set is built)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", required=True)
    parser.add_argument("--clips-dir", default=None, help="where the clips go (default <out>/clips; a large set is "
                        "kept off the folder that is synced to Drive)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = Path(args.clips_dir) if args.clips_dir else out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    labels = {r["id"]: r for r in map(json.loads, Path(args.tts_text).read_text(encoding="utf-8").splitlines())}
    origins = [json.loads(x) for x in Path(args.origins).read_text(encoding="utf-8").splitlines() if x.strip()]
    texts = {}
    for name in args.splits:
        for line in open(Path(args.synth) / name / f"{name}.jsonl", encoding="utf-8"):
            s = json.loads(line)
            texts[s["id"]] = s.get("audio_text") or ""
    rng = random.Random(args.seed)
    excluded = {x.strip() for f in args.exclude for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()}
    wanted = {}   # tts id -> origin, a reserve of 30% for failed readings
    for name in args.splits:
        rows = [o for o in origins if o["split"] == name and o["turn"] == "final" and o["id"] not in excluded]
        rng.shuffle(rows)
        for o in (rows[: int(args.n * 1.3) + 10] if args.n else rows):
            wanted[o["tts_id"]] = o
    found = set()
    for shard in args.shards:
        with tarfile.open(shard) as t:
            for m in t:
                stem = Path(m.name).stem
                if m.isfile() and m.name.endswith(".wav") and stem in wanted and stem not in found:
                    data = t.extractfile(m).read()
                    (clips / f"{stem}.wav").write_bytes(data)
                    found.add(stem)
    lines, report = [], Counter()
    for name in args.splits:
        kept = [o for o in wanted.values() if o["split"] == name and o["tts_id"] in found]
        kept = kept[: args.n] if args.n else kept
        report[f"{name}: candidates"] = sum(o["split"] == name for o in wanted.values())
        report[f"{name}: with a recording, kept"] = len(kept)
        (out / f"{name}_ids.txt").write_text("".join(o["id"] + "\n" for o in kept), encoding="utf-8")
        for o in kept:
            lines.append({"id": o["id"], "split": name, "tts_id": o["tts_id"], "text": labels[o["tts_id"]]["label"],
                          "audio_text": texts[o["id"]], "region": labels[o["tts_id"]]["region"],
                          "clip": str((clips / f"{o['tts_id']}.wav").resolve())})
    (out / "final_text.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
                                          encoding="utf-8")
    body = ["# TTS measuring set (round 17, step 2.0)", "", "| count | n |", "|---|---|"]
    body += [f"| {k} | {v} |" for k, v in report.items()]
    body += ["", "regions: " + ", ".join(f"{k} {v}" for k, v in Counter(x["region"] for x in lines).items()), "",
             "## 10 rows (scenario text | what the voice read)", ""]
    body += [f"- {x['audio_text']}\n  - {x['text']}" for x in lines[:: max(1, len(lines) // 10)][:10]]
    (out / "report.md").write_text("\n".join(body) + "\n", encoding="utf-8")
    print("\n".join(body))


if __name__ == "__main__":
    main()
