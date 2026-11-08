"""Word error rate of a transcript cache (eval/cache_asr.py) against the reference transcripts, per id list. With a
cross-fitted cache, the train_fit WER should be close to the dev WER: a much lower train_fit WER would mean the
recogniser had heard those files in training, and the LLM would then learn from transcripts that are too clean.

    python eval/cache_wer.py --data /content/data/train --cache train_system_a_phowhisper_ft_bias10.jsonl \
        --ids eval/splits/train_fit.txt eval/splits/train_dev.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.normalize import corpus_rates, oracle_rates  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl, user_turns  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()
    split = Split.load(args.data)
    cache = {r["id"]: r for r in read_jsonl(args.cache)}
    print("| ids | samples | WER all turns | final WER | final oracle WER |\n|---|---|---|---|---|")
    for path in args.ids:
        ids = [x for x in Path(path).read_text().split() if x in cache]
        turns, finals = [], []
        for s in split.subset(ids):
            row = cache[s["id"]]
            for t in user_turns(s):
                if t.is_final:
                    finals.append((t.reference or "", row["final_nbest"] or [""]))
                    turns.append((t.reference or "", (row["final_nbest"] or [""])[0]))
                else:
                    turns.append((t.reference or "", row["history"].get(str(t.index), row["history"].get(t.index, ""))))
        print(f"| {Path(path).stem} | {len(ids)} | {corpus_rates(turns)['wer']:.4f} | "
              f"{corpus_rates([(r, h[0]) for r, h in finals])['wer']:.4f} | {oracle_rates(finals)['wer']:.4f} |")


if __name__ == "__main__":
    main()
