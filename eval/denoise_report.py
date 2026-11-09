"""Round 18: does a speech denoiser before the recogniser lower the word error rate of the final request? Compares a
base transcript cache with denoised ones (eval/cache_asr.py with asr.args.preprocess.denoise=...), also used only on
files whose noise floor is above a threshold (selective: the base transcript is kept for the other files, so what the
LLM is used to changes only where the audio is noisy). Writes a table and, per variant, the merged cache and the ids
whose final 1-best changed (the input of the agent gate).

    python eval/denoise_report.py --data /content/data/train --ids eval/splits/train_dev.txt \
        --base runs/round18/asr_base_dev.jsonl --variant dn=runs/round18/asr_dn_dev.jsonl \
        --floors -60 -50 -40 --out runs/round18/denoise_dev.md --merged runs/round18/merged_dev
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.audio import load_audio, noise_floor_db  # noqa: E402
from lifemate.asr.normalize import corpus_rates, error_counts  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl, write_jsonl  # noqa: E402


def top1(row: dict) -> str:
    return (row.get("final_nbest") or [""])[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--variant", nargs="+", required=True, metavar="NAME=CACHE")
    parser.add_argument("--floors", nargs="*", type=float, default=[-60.0, -50.0, -40.0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--merged", default=None, help="folder for the merged caches and changed-id files")
    args = parser.parse_args()

    split = Split.load(args.data)
    ids = [x for x in Path(args.ids).read_text().split() if x.strip()]
    samples = split.subset(ids)
    base = {r["id"]: r for r in read_jsonl(args.base)}
    variants = {}
    for item in args.variant:
        name, _, path = item.partition("=")
        variants[name] = {r["id"]: r for r in read_jsonl(path)}
    samples = [s for s in samples if s["id"] in base and all(s["id"] in v for v in variants.values())]
    floor = {s["id"]: noise_floor_db(load_audio(split.audio_path(s["audio"]))) for s in samples}
    ref = {s["id"]: s.get("audio_text") or "" for s in samples}

    def wer(choice: dict[str, dict]) -> float:
        return corpus_rates([(ref[i], top1(choice[i])) for i in ref])["wer"]

    def per_sample(row_of: dict[str, dict]) -> dict[str, int]:
        return {i: error_counts(ref[i], top1(row_of[i]))["word_errors"] for i in ref}

    base_err = per_sample(base)
    lines = [f"# Denoiser before the recogniser: {Path(args.ids).stem} ({len(samples)} requests)", "",
             f"noise floor of the final request: median {sorted(floor.values())[len(floor) // 2]:.1f} dB; "
             + ", ".join(f"above {t:.0f} dB: {sum(f > t for f in floor.values())}" for t in args.floors), "",
             "| variant | used on | final WER | vs base | 1-best changed | fewer errors | more errors |",
             "|---|---|---|---|---|---|---|",
             f"| base | - | {wer(base):.4f} | - | - | - | - |"]
    out_dir = Path(args.merged) if args.merged else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in variants.items():
        for t in [None] + list(args.floors):
            use = {i for i in ref if t is None or floor[i] > t}
            merged = {i: (rows[i] if i in use else base[i]) for i in ref}
            err = per_sample(merged)
            changed = [i for i in ref if top1(merged[i]) != top1(base[i])]
            label = f"{name}" + ("" if t is None else f" floor>{t:.0f}")
            lines.append(f"| {label} | {len(use)} | {wer(merged):.4f} | {wer(merged) - wer(base):+.4f} | {len(changed)} | "
                         f"{sum(err[i] < base_err[i] for i in ref)} | {sum(err[i] > base_err[i] for i in ref)} |")
            if out_dir:
                tag = name + ("" if t is None else f"_f{abs(int(t))}")
                write_jsonl(out_dir / f"cache_{tag}.jsonl", [merged[i] for i in ref] +
                            [r for i, r in base.items() if i not in ref])
                (out_dir / f"changed_{tag}.txt").write_text("\n".join(changed) + "\n")
    lines += ["", "fewer / more errors: requests whose final 1-best has fewer / more word errors than the base."]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
