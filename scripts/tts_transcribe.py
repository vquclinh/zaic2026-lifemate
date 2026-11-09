"""Round 17, step 2.1 (GPU): the recordings of scripts/tts_eval_set.py through the recogniser of the system (the same
model, beams, N-best and bias prompt as the submission), and three transcript caches of the same requests that only
differ in the final request:

    python scripts/tts_transcribe.py --config <system yaml> --set-dir runs/round17/tts_eval \
        --synth /content/synth15 --base-cache runs/round17/tts_eval/cache_syn.jsonl --out runs/round17/tts_eval

  cache_text.jsonl  the words the voice read (a perfect recogniser)
  cache_syn.jsonl   (--base-cache, from scripts/noisy_cache.py --final-text) synthetic noise of the error model the
                    agent's scenario training data was made with, over the same words
  cache_real.jsonl  the real N-best of the recogniser on the recording
History turns are the same in the three (the carrier's real transcripts, from --base-cache). Writes wer.md: final
request WER of the synthetic and the real 1-best against the words read (and the oracle of the 3-best), next to the
real dev WER of the recogniser (8.2%).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr import build_asr  # noqa: E402
from lifemate.asr.biasing import bias_text  # noqa: E402
from lifemate.asr.ngram import canon_words  # noqa: E402
from lifemate.asr.normalize import _edit_distance, corpus_rates, oracle_rates  # noqa: E402
from lifemate.config import load_config  # noqa: E402
from lifemate.runtime.determinism import set_determinism  # noqa: E402


def wer_words(pairs: list[tuple[str, str]]) -> float:
    """WER with every number read out in words (asr/ngram.py canon_words): "5" and "năm" are the same word."""
    errors = sum(_edit_distance(canon_words(a), canon_words(b)) for a, b in pairs)
    return errors / max(1, sum(len(canon_words(a)) for a, _ in pairs))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set-dir", required=True, help="--out of scripts/tts_eval_set.py")
    parser.add_argument("--synth", required=True, help="folder of the scenario splits")
    parser.add_argument("--base-cache", required=True, help="scripts/noisy_cache.py --final-text output")
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--mirror", default=None, help="a copy of cache_real.jsonl kept up to date every 200 requests "
                        "(on Drive: a lost runtime continues from it)")
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    set_determinism(config.runtime.seed, config.runtime.batch_invariant)
    d, out = Path(args.set_dir), Path(args.out)
    rows = [json.loads(x) for x in (d / "final_text.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    base = {r["id"]: r for r in map(json.loads, Path(args.base_cache).read_text(encoding="utf-8").splitlines())}
    samples = {}
    for split in {r["split"] for r in rows}:
        for line in open(Path(args.synth) / split / f"{split}.jsonl", encoding="utf-8"):
            s = json.loads(line)
            samples[s["id"]] = s
    real_path = out / "cache_real.jsonl"
    if args.mirror and Path(args.mirror).is_file() and (not real_path.is_file() or
                                                        Path(args.mirror).stat().st_size > real_path.stat().st_size):
        shutil.copy(args.mirror, real_path)
    done = {}
    if real_path.is_file():   # a stopped run continues
        for line in real_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:   # a line cut by a lost runtime
                continue
            done[r["id"]] = r
        real_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()),
                             encoding="utf-8")
    asr = build_asr(config.asr.kind, **config.asr.args)
    t0 = time.monotonic()
    with real_path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if r["id"] in done:
                continue
            context = bias_text(samples[r["id"]], config.asr.bias_terms, extended=config.asr.bias_extended)
            start = time.monotonic()
            nbest = asr.transcribe([r["clip"]], nbest=config.asr.nbest, contexts=[context])[0] or [""]
            row = {"id": r["id"], "final_nbest": nbest, "history": base[r["id"]]["history"],
                   "seconds": round(time.monotonic() - start, 3), "noise": "tts_real"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[r["id"]] = row
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(rows)} ({time.monotonic() - t0:.0f} s)", flush=True)
            if args.mirror and len(done) % 200 == 0:
                shutil.copy(real_path, args.mirror)
    if args.mirror:
        shutil.copy(real_path, args.mirror)
    with (out / "cache_text.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "final_nbest": [r["text"]], "history": base[r["id"]]["history"],
                                "seconds": 0.0, "noise": "none"}, ensure_ascii=False) + "\n")
    lines = ["# Final-request WER on the TTS measuring set (round 17, step 2.1)", "",
             "Reference: the words the voice read. Real dev WER of the same recogniser: 0.0819 (1-best), 0.0660 "
             "(3-best oracle). (w): numbers read out in words on both sides.", "",
             "| split | requests | synthetic 1-best | real 1-best | real 3-best oracle | synthetic (w) | real (w) |",
             "|---|---|---|---|---|---|---|"]
    for split in sorted({r["split"] for r in rows}) + ["all"]:
        part = [r for r in rows if split in ("all", r["split"])]
        syn = corpus_rates([(r["text"], base[r["id"]]["final_nbest"][0]) for r in part])["wer"]
        real = corpus_rates([(r["text"], done[r["id"]]["final_nbest"][0]) for r in part])["wer"]
        orc = oracle_rates([(r["text"], done[r["id"]]["final_nbest"]) for r in part])["wer"]
        syn_w = wer_words([(r["text"], base[r["id"]]["final_nbest"][0]) for r in part])
        real_w = wer_words([(r["text"], done[r["id"]]["final_nbest"][0]) for r in part])
        lines.append(f"| {split} | {len(part)} | {syn:.4f} | {real:.4f} | {orc:.4f} | {syn_w:.4f} | {real_w:.4f} |")
    lines += ["", "## 15 requests (read | synthetic | real)", ""]
    for r in rows[:: max(1, len(rows) // 15)][:15]:
        lines += [f"- {r['text']}", f"  - syn:  {base[r['id']]['final_nbest'][0]}",
                  f"  - real: {done[r['id']]['final_nbest'][0]}"]
    (out / "wer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
