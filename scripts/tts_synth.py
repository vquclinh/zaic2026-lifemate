"""Reads the rows of scripts/make_tts_text.py aloud with VieNeu-TTS v3 Turbo (Apache-2.0) and writes a manifest for
scripts/train_asr.py --extra (ASR round 15).

Runs in its own runtime (notebook 13), since vieneu pins its own torch:  pip install "vieneu==3.8.3"

    python scripts/tts_synth.py --text runs/round15/tts_text.jsonl --out runs/round15/tts --batch 32

Voices: the model's preset voices, grouped by the region in their metadata (Bắc / Trung / Nam); each row is read by the
least used voice of its region, or of any region once that one has read 1.5x the average (pick_voice), so the voices
read about equal shares. With --clone-dir, wav files under clone-dir/<north|central|south>/ are added as voices of that
region (zero-shot cloning from 3-8 s clips; only clips you have the right to clone). A region with no voice borrows the
voices of all regions.

Output: <out>/audio/<id>.wav (16 kHz mono 16-bit, what the recogniser reads) and <out>/manifest.jsonl with
{"audio": "audio/<id>.wav", "label", "region", "voice", "seconds"}. A rerun skips rows already in the manifest. Rows
whose audio is far too short or too long for their words (a failed reading) are left out and counted.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REGION = {"Bắc": "north", "Trung": "central", "Nam": "south"}
SR_OUT = 16000


def to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    import soxr
    out = soxr.resample(wav.astype(np.float32), sr, SR_OUT) if sr != SR_OUT else wav.astype(np.float32)
    peak = float(np.abs(out).max()) if len(out) else 0.0
    return out / peak * 0.95 if peak > 0.95 else out


def plausible(seconds: float, words: int) -> bool:
    """Vietnamese speech runs at about 3 to 6 syllables a second; allow a wide band around it."""
    return 0.12 * words <= seconds <= 0.6 * words + 1.5


def voice_regions(tts) -> dict[str, str | None]:
    """Preset voice -> north / central / south. v3 Turbo keeps the region out of tts._preset_voices (its loader copies
    only the description, gender and style), so it is read from the package's voice file, or else from the
    description "<gender> · <region> · <style>" (its SECOND field: "Nam" first is the gender, male)."""
    import vieneu
    asset = Path(vieneu.__file__).parent / "assets" / "voices_v3_turbo.json"
    known = {}
    if asset.is_file():
        known = {n: v.get("region") for n, v in json.loads(asset.read_text(encoding="utf-8")).get("presets", {}).items()}
    out = {}
    for name, preset in tts._preset_voices.items():
        region = preset.get("region") or known.get(name)
        if not region:
            parts = [x.strip() for x in str(preset.get("description", "")).split("·")]
            region = parts[1] if len(parts) > 1 else None
        out[name] = REGION.get(region)
    return out


def pick_voice(mine: list, every: list, load: dict, rng: random.Random, cap: float = 1.5) -> str:
    """A voice of the row's region, the least used one (ties at random); when even that one has read more than `cap`
    times the average, the least used voice of any region. Without the cap the 2 central voices would read 30% of
    the file (a central row has 2 voices to go to, a northern one 15), and the recogniser would hear two speakers a
    third of the time."""
    def least(group):
        low = min(len(load[n]) for n, _ in group)
        return rng.choice([n for n, _ in group if len(load[n]) == low])
    name = least(mine)
    average = sum(len(v) for v in load.values()) / len(every)
    return name if len(load[name]) <= cap * average + 1 else least(every)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start", type=int, default=0, help="first row to read (shards)")
    parser.add_argument("--limit", type=int, default=0, help="read at most N rows from --start (0 = all)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--clone-dir", default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=15)
    args = parser.parse_args()

    import soundfile as sf
    from vieneu import Vieneu

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = set()
    if manifest.is_file():
        done = {json.loads(x)["audio"] for x in manifest.read_text(encoding="utf-8").splitlines() if x.strip()}
    rows = [json.loads(x) for x in Path(args.text).read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = rows[args.start:args.start + args.limit if args.limit else None]
    todo = [r for r in rows if f"audio/{r['id']}.wav" not in done]

    tts = Vieneu()
    voices: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    regions = voice_regions(tts)
    unknown = sorted(n for n, r in regions.items() if r is None)
    assert not unknown, f"no region for the preset voices {unknown}"
    for name, region in regions.items():
        voices[region].append((name, {"voice": name}))
    assert len(voices) == 3, f"preset voices of only {sorted(voices)}: regions not read (see voice_regions)"
    if args.clone_dir:
        for region in ("north", "central", "south"):
            for p in sorted(Path(args.clone_dir, region).glob("*.wav")):
                voices[region].append((f"clone:{p.stem}", {"ref_audio": str(p)}))
    every = [v for vs in voices.values() for v in vs]
    print("voices:", {r: len(v) for r, v in voices.items()}, f"| rows {len(rows)}, to read {len(todo)}", flush=True)

    rng = random.Random(args.seed)
    by_voice: dict[str, list[dict]] = defaultdict(list)
    spec = {name: kw for name, kw in every}
    for r in todo:
        name = pick_voice(voices.get(r["region"]) or every, every, by_voice, rng)
        by_voice[name].append(r)
    print("rows per voice:", sorted(len(v) for v in by_voice.values()), flush=True)

    bad, t0, n = Counter(), time.monotonic(), 0
    with manifest.open("a", encoding="utf-8") as f:
        for name, items in by_voice.items():
            for i in range(0, len(items), args.batch):
                chunk = items[i:i + args.batch]
                try:
                    wavs = tts.infer_batch([r["speak"] for r in chunk], temperature=args.temperature,
                                           apply_watermark=False, batch_size=args.batch, **spec[name])
                except Exception as err:  # noqa: BLE001 - one bad batch must not stop hours of synthesis
                    print(f"batch failed ({name}): {err}", flush=True)
                    bad["error"] += len(chunk)
                    continue
                for r, w in zip(chunk, wavs):
                    a = to_16k(np.asarray(w), tts.sample_rate)
                    sec = len(a) / SR_OUT
                    if not plausible(sec, len(r["speak"].split())):
                        bad["length"] += 1
                        continue
                    rel = f"audio/{r['id']}.wav"
                    sf.write(out / rel, a, SR_OUT, subtype="PCM_16")
                    f.write(json.dumps({"audio": rel, "label": r["label"], "region": r["region"], "voice": name,
                                        "seconds": round(sec, 2)}, ensure_ascii=False) + "\n")
                    n += 1
                f.flush()
                print(f"{n}/{len(todo)} read, {dict(bad)} dropped, {time.monotonic() - t0:.0f}s", flush=True)
    print(f"done: {n} new rows in {manifest} ({dict(bad)} dropped)", flush=True)


if __name__ == "__main__":
    main()
