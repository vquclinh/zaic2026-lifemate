"""Audio features of a set of recordings, and one set compared with another (round 24 EDA).

Added audio (TTS, augmented copies) should look like the real recordings before a recogniser is trained on it: the
organisers' train and public audio have the same distributions (16 kHz mono, speech level about -21 dB, SNR
p10/p50/p90 about 19/39/68 dB, two pitch groups near 113 and 230 Hz), and the lowest-SNR third carries most of the
recognition errors.

    python scripts/audio_eda.py features --audio "/content/data/train/audio/*/*.wav" --out runs/round24/audio_real.jsonl
    python scripts/audio_eda.py features --audio "/content/tts0/**/*.wav" --max 2000 --out runs/round24/audio_tts.jsonl
    python scripts/audio_eda.py compare --ref runs/round24/audio_real.jsonl --new runs/round24/audio_tts.jsonl \
        --out runs/round24/audio_tts_vs_real.md

Features per file (frames of 20 ms): dur (s), span (first to last voiced frame, s), snr (p90 - p10 frame energy, dB),
floor and level (p10 and p90 frame energy, dB), peak, clip (share of samples above 0.99), lead and tail silence (s),
max_pause (longest silent run inside the span, s), hf (share of voiced energy above 4 kHz), centroid (Hz), f0
(median pitch of voiced frames, Hz), cutoff (band edge: 99.9% of the voiced energy lies below it, Hz); with --texts
(a `texts` file: the transcript of each file), words and rate (words per second of span). `compare` prints p10/p50/p90 of both sets and the Kolmogorov-Smirnov distance
(0 = same distribution, 1 = disjoint); a feature above --flag (default 0.2) is marked.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.audio import load_audio
from lifemate.asr.match import cutoff_hz, fit_eq, spectrum_db, words_of
from lifemate.io.dataset import Split, user_turns

SR, FRAME = 16000, 320
FEATURES = ("dur", "span", "snr", "floor", "level", "peak", "clip", "lead", "tail", "max_pause", "hf", "centroid", "f0",
            "cutoff", "rate")


def pitch(audio: np.ndarray, frames: list[int]) -> float:
    """Median autocorrelation pitch (60-400 Hz) over at most 60 voiced frames; nan when none is periodic."""
    out = []
    for i in frames[:: max(1, len(frames) // 60)]:
        x = audio[i * FRAME: i * FRAME + 2 * FRAME]
        if len(x) < 2 * FRAME:
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[2 * FRAME - 1:]
        lo, hi = SR // 400, SR // 60
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[0] > 0 and ac[k] / ac[0] > 0.45:
            out.append(SR / k)
    return float(np.median(out)) if out else float("nan")


def features(audio: np.ndarray) -> dict | None:
    """The features of one mono 16 kHz waveform; None when it has no voiced frame."""
    n = len(audio) // FRAME
    if n < 3:
        return None
    frames = audio[: n * FRAME].reshape(n, FRAME)
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    floor, level = np.percentile(db, 10), np.percentile(db, 90)
    voiced = db > floor + 0.35 * (level - floor)
    idx = np.where(voiced)[0]
    if not len(idx):
        return None
    runs, cur = [], 0
    for v in voiced[idx[0]: idx[-1] + 1]:
        if not v:
            cur += 1
        else:
            if cur:
                runs.append(cur * FRAME / SR)
            cur = 0
    spec = np.abs(np.fft.rfft(frames[voiced] * np.hanning(FRAME), axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1 / SR)
    total = spec.sum() + 1e-12
    return {"dur": len(audio) / SR, "span": (idx[-1] - idx[0] + 1) * FRAME / SR, "snr": float(level - floor),
            "floor": float(floor), "level": float(level), "peak": float(np.abs(audio).max()),
            "clip": float((np.abs(audio) > 0.99).mean()), "lead": idx[0] * FRAME / SR,
            "tail": (n - 1 - idx[-1]) * FRAME / SR, "max_pause": max(runs) if runs else 0.0,
            "hf": float(spec[:, freqs >= 4000].sum() / total), "centroid": float((spec.sum(0) * freqs).sum() / total),
            "f0": pitch(audio, list(idx)), "cutoff": cutoff_hz(audio, voiced)}


def _spectrum(path: str):
    try:
        return spectrum_db(load_audio(path))
    except Exception:  # noqa: BLE001
        return None


def eq_table(eq: dict) -> str:
    at = (100, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 4000, 6000)
    own = list((eq.get("donors") or {}).values())
    pct = lambda f: " / ".join(f"{x:+.1f}" for x in np.percentile([np.interp(f, eq["freqs"], d) for d in own], [10, 50, 90]))
    rows = [f"| {f} Hz | {np.interp(f, eq['freqs'], eq['db']):+.1f} dB |" + (f" {pct(f)} |" if own else "") for f in at]
    head = ["| frequency | shared gain | one curve per recording: p10 / p50 / p90 |", "|---|---|---|"] if own else \
        ["| frequency | gain |", "|---|---|"]
    title = f"# Equaliser: TTS clips ({eq['new']}) towards the real recordings ({eq['ref']}; {len(own)} curves of their own)"
    return "\n".join([title, "", *head, *rows]) + "\n"


def _one(path: str) -> dict:
    try:
        f = features(load_audio(path))
    except Exception as e:  # noqa: BLE001  (a broken file is a finding, not a crash)
        return {"path": path, "error": str(e)}
    return {"path": path, **(f or {"error": "no voiced frame"})}


def ks(a: np.ndarray, b: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of two samples."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def values(rows: list[dict], key: str) -> np.ndarray:
    v = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and not math.isnan(r[key])]
    return np.array(v, dtype=float)


def compare(ref: list[dict], new: list[dict], flag: float = 0.2) -> str:
    lines = [f"# Audio features: new set ({len(new)} files) against the reference ({len(ref)} files)", "",
             f"files with an error: reference {sum('error' in r for r in ref)}, new {sum('error' in r for r in new)}", "",
             "| feature | reference p10 / p50 / p90 | new p10 / p50 / p90 | KS distance | |", "|---|---|---|---|---|"]
    pct = lambda v: " / ".join(f"{x:.3g}" for x in np.percentile(v, [10, 50, 90])) if len(v) else "-"
    for key in FEATURES:
        a, b = values(ref, key), values(new, key)
        d = ks(a, b) if len(a) and len(b) else float("nan")
        lines.append(f"| {key} | {pct(a)} | {pct(b)} | {d:.2f} | {'DIFFERENT' if d > flag else ''} |")
    return "\n".join(lines) + "\n"


def read_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def real_path(path: str | Path) -> str:
    return str(Path(path).resolve())


def split_texts(split_dir: str, ids_file: str | None = None) -> list[dict]:
    """The reference transcript of every user turn of a labelled split (all ids, or those of ids_file)."""
    split = Split.load(split_dir)
    ids = set(Path(ids_file).read_text().split()) if ids_file else None
    return [{"path": real_path(split.audio_path(t.audio)), "text": t.reference}
            for s in split.samples if ids is None or s["id"] in ids for t in user_turns(s) if t.reference]


def manifest_texts(manifests: list[str]) -> list[dict]:
    """The label of every clip of TTS manifests ({"audio", "label"}; relative audio paths are next to the manifest)."""
    out = []
    for m in manifests:
        for r in read_rows(m):
            audio = Path(r["audio"])
            out.append({"path": real_path(audio if audio.is_absolute() else Path(m).parent / audio), "text": r["label"]})
    return out


def with_rate(row: dict, texts: dict[str, str]) -> dict:
    """Adds words and rate (words per second of span) to a features row whose file has a transcript."""
    text = texts.get(real_path(row["path"]))
    if text is not None and row.get("span"):
        row = {**row, "words": words_of(text), "rate": words_of(text) / row["span"]}
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--audio", nargs="+", required=True, help="glob patterns of wav files (** allowed)")
    f.add_argument("--max", type=int, default=0, help="take this many files, evenly spread (0 = all)")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--texts", default=None, help="a `texts` file: words and speaking rate are added")
    f.add_argument("--out", required=True)
    e = sub.add_parser("eq", help="the equaliser from the TTS clips' mean spectrum to the real recordings' one")
    e.add_argument("--ref", required=True, help="features file of the real recordings (its paths are read)")
    e.add_argument("--new", required=True, help="features file of the TTS clips as recorded")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--out", required=True, help="eq.json (and eq.md next to it)")
    t = sub.add_parser("texts", help="the transcript of each audio file: from a labelled split or from TTS manifests")
    t.add_argument("--split", default=None)
    t.add_argument("--ids", default=None)
    t.add_argument("--manifest", nargs="*", default=[])
    t.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--flag", type=float, default=0.2)
    c.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.cmd == "eq":
        spectra, kept = [], []
        for path in (args.ref, args.new):
            paths = [r["path"] for r in read_rows(path) if "error" not in r]
            with ProcessPoolExecutor(args.workers) as pool:
                pairs = [(p, s) for p, s in zip(paths, pool.map(_spectrum, paths, chunksize=16)) if s is not None]
            kept.append([p for p, _ in pairs])
            spectra.append([s for _, s in pairs])
        eq = fit_eq(spectra[0], spectra[1], kept[0])
        Path(args.out).write_text(json.dumps(eq), encoding="utf-8")
        Path(args.out).with_suffix(".md").write_text(eq_table(eq), encoding="utf-8")
        print(eq_table(eq))
    elif args.cmd == "texts":
        rows = (split_texts(args.split, args.ids) if args.split else []) + manifest_texts(args.manifest)
        Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(json.dumps({"files": len(rows), "out": args.out}))
    elif args.cmd == "features":
        paths = sorted({p for pattern in args.audio for p in glob.glob(pattern, recursive=True)})
        if args.max and len(paths) > args.max:
            paths = [paths[int(i * len(paths) / args.max)] for i in range(args.max)]
        texts = {r["path"]: r["text"] for r in read_rows(args.texts)} if args.texts else {}
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [with_rate(row, texts) if texts and "error" not in row else row
                    for row in pool.map(_one, paths, chunksize=16)]
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(json.dumps({"files": len(paths), "with a rate": sum("rate" in r for r in rows), "out": args.out}))
    else:
        text = compare(read_rows(args.ref), read_rows(args.new), args.flag)
        Path(args.out).write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
