"""Word error rate of an ASR benchmark run broken down by audio conditions: noise floor, longest pause inside the
utterance and duration (notebook 01). Tells whether errors come from the noise or the artificial pauses of the
organiser audio.

    python eval/asr_error_analysis.py --data /content/data/train --asr /content/runs/asr_dev_pho/asr_phowhisper_large_bias10.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.audio import frame_db, load_audio, voiced_frames  # noqa: E402
from lifemate.asr.normalize import error_counts  # noqa: E402
from lifemate.io.dataset import Split, user_turns  # noqa: E402


def features(audio: np.ndarray) -> tuple[float, float, float]:
    db = frame_db(audio)
    voiced = voiced_frames(audio)
    idx = np.where(voiced)[0]
    longest, run = 0, 0
    for v in (voiced[idx[0]:idx[-1] + 1] if len(idx) else []):
        run = 0 if v else run + 1
        longest = max(longest, run)
    floor = float(np.percentile(db, 10)) if len(db) else 0.0
    return floor, longest * 0.02, len(audio) / 16000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--asr", required=True, help="asr_<variant>.jsonl written by eval/asr_benchmark.py")
    args = parser.parse_args()
    split = Split.load(args.data)
    by_id = {s["id"]: s for s in split.samples}
    table = []
    for line in Path(args.asr).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        turn = next(t for t in user_turns(by_id[r["id"]]) if t.index == r["turn"])
        e = error_counts(r["ref"], (r["hyps"] or [""])[0])
        table.append((*features(load_audio(split.audio_path(turn.audio))), e["word_errors"], e["words"]))

    def show(title, col, edges):
        print(f"\n{title}\n| range | turns | WER |\n|---|---|---|")
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [t for t in table if lo <= t[col] < hi]
            if sel:
                print(f"| {lo} to {hi} | {len(sel)} | {sum(t[3] for t in sel) / max(1, sum(t[4] for t in sel)):.3f} |")

    print(f"{Path(args.asr).name}: {len(table)} turns")
    show("noise floor (dB, higher = noisier)", 0, [-200, -70, -55, -45, -35, 0])
    show("longest pause inside the utterance (s)", 1, [0, 0.2, 0.4, 0.8, 10])
    show("duration (s)", 2, [0, 3, 6, 10, 30])


if __name__ == "__main__":
    main()
