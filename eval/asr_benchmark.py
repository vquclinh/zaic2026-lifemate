"""ASR benchmark on real organiser audio (train has reference transcripts for every user turn).

For each variant: corpus WER / CER of the 1-best on all user turns, oracle WER of the N-best list on the final
requests (the most an N-best prompt can recover), and seconds per audio. Results go to <out>/asr_<variant>.jsonl
(per turn) and <out>/asr_summary.md.

    python eval/asr_benchmark.py --data /content/data/train --ids eval/splits/train_dev.txt \
        --variants eval/asr_variants.yaml --only qwen3_asr_vi phowhisper_large --nbest 3 --out result/asr
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr import build_asr  # noqa: E402
from lifemate.asr.biasing import bias_text  # noqa: E402
from lifemate.asr.normalize import corpus_rates, oracle_rates  # noqa: E402
from lifemate.io.dataset import Split, user_turns, write_jsonl  # noqa: E402


def run_variant(name: str, spec: dict, split: Split, samples: list[dict], nbest: int, out: Path) -> dict:
    asr = build_asr(spec["kind"], **spec.get("args", {}))
    bias = spec.get("bias_terms", 0)
    rows, start = [], time.monotonic()
    for sample in samples:
        context = bias_text(sample, bias)
        for turn in user_turns(sample):
            k = nbest if turn.is_final else 1
            t0 = time.monotonic()
            hyps = asr.transcribe([str(split.audio_path(turn.audio))], nbest=k, contexts=[context])[0] or [""]
            rows.append({"id": sample["id"], "turn": turn.index, "final": turn.is_final, "ref": turn.reference or "",
                         "hyps": hyps, "seconds": round(time.monotonic() - t0, 3)})
    elapsed = time.monotonic() - start
    write_jsonl(out / f"asr_{name}.jsonl", rows)
    del asr
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass
    all_turns = corpus_rates([(r["ref"], r["hyps"][0]) for r in rows])
    finals = [r for r in rows if r["final"]]
    return {"variant": name, "turns": len(rows), "wer": all_turns["wer"], "cer": all_turns["cer"],
            "final_wer": corpus_rates([(r["ref"], r["hyps"][0]) for r in finals])["wer"],
            "final_oracle_wer": oracle_rates([(r["ref"], r["hyps"]) for r in finals])["wer"],
            "seconds_per_turn": elapsed / max(1, len(rows))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--variants", default=str(Path(__file__).resolve().parent / "asr_variants.yaml"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--nbest", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="result/asr")
    parser.add_argument("--model-dir", default=None,
                        help="folder with downloaded checkpoints; 'org/name' becomes <model-dir>/name when it exists")
    args = parser.parse_args()

    split = Split.load(args.data)
    ids = [x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()] if args.ids else None
    samples = split.subset(ids) if ids else split.samples
    samples = samples[: args.limit] if args.limit else samples
    variants = yaml.safe_load(Path(args.variants).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, spec in variants.items():
        if args.only and name not in args.only:
            continue
        model = (spec.get("args") or {}).get("model")
        if args.model_dir and model and (Path(args.model_dir) / model.split("/")[-1]).is_dir():
            spec = {**spec, "args": {**spec["args"], "model": str(Path(args.model_dir) / model.split("/")[-1])}}
        print(f"== {name}", flush=True)
        results.append(run_variant(name, spec, split, samples, args.nbest, out))
        print(json.dumps(results[-1]), flush=True)
    table = ["| variant | turns | WER | CER | final WER | final oracle WER (N-best) | s / turn |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        table.append(f"| {r['variant']} | {r['turns']} | {r['wer']:.4f} | {r['cer']:.4f} | {r['final_wer']:.4f} | "
                     f"{r['final_oracle_wer']:.4f} | {r['seconds_per_turn']:.3f} |")
    (out / "asr_summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
