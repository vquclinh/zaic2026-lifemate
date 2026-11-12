"""Writes N synthetic clips after lifemate/asr/match.py (as scripts/train_asr.py --extra-match does at training time),
so scripts/audio_eda.py can compare them with the real recordings before any training (round 27, S1). The clips'
labels go to <out>/manifest.jsonl, so their speaking rate can be measured too (audio_eda.py texts --manifest).

    python scripts/tts_match.py --extra runs/round15/tts/manifest.jsonl --donors runs/round27/audio_real.jsonl \
        --noise-from /content/data/train --n 2000 --out /content/tts_matched
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_asr import noise_bank, read_extra, select_ids

from lifemate.asr.audio import load_audio
from lifemate.asr.match import match_real, usable, words_of
from lifemate.io.dataset import Split, user_turns


def write_wav(path: Path, audio: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", nargs="+", required=True, help="TTS manifests (jsonl: audio, label)")
    parser.add_argument("--donors", required=True, help="scripts/audio_eda.py features of real recordings")
    parser.add_argument("--noise-from", required=True, help="the train split: noise from its non-speech parts")
    parser.add_argument("--ids", default=str(Path(__file__).resolve().parents[1] / "eval" / "splits" / "train_fit.txt"))
    parser.add_argument("--eq", default=None, help="scripts/audio_eda.py eq: the equaliser towards the real spectrum")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    donors = [r for r in map(json.loads, Path(args.donors).read_text(encoding="utf-8").splitlines()) if usable(r)]
    assert donors, "no usable donor row (level, floor, lead, tail, cutoff)"
    split = Split.load(args.noise_from)
    paths = [str(split.audio_path(t.audio)) for s in split.subset(select_ids(args.ids, 2, None)) for t in user_turns(s)]
    random.Random(args.seed).shuffle(paths)
    bank = noise_bank(paths)
    items = read_extra(args.extra)
    picked = rng.sample(items, min(args.n, len(items)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eq = json.loads(Path(args.eq).read_text()) if args.eq else None
    own = sum(d.get("path") in (eq or {}).get("donors", {}) for d in donors)
    assert not (eq or {}).get("donors") or own, "no donor has a curve of its own: --eq was fitted on another --donors file"
    rows = []
    for k, (path, label, _) in enumerate(picked):
        write_wav(out / f"m{k:05d}.wav", match_real(load_audio(path), rng.choice(donors), bank, rng, words_of(label), eq))
        rows.append({"audio": f"m{k:05d}.wav", "label": label})
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"clips": len(picked), "donors": len(donors), "donors with a speaking rate": sum("rate" in d for d in donors), "equaliser": bool(eq), "donors with their own curve": own,
                      "noise segments": len(bank), "out": str(out)}))


if __name__ == "__main__":
    main()
