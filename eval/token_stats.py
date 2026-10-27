"""Prompt length statistics with a real tokenizer and chat template (reference transcripts stand in for ASR, three
copies of the final request mimic a 3-best list). Tells whether max_prompt_tokens / max_model_len fit, and how often
the trimming steps are needed.

    python eval/token_stats.py --data /content/data/public_test --tokenizer Qwen/Qwen3.5-4B
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.io.catalog import Catalog  # noqa: E402
from lifemate.io.dataset import Split, user_turns  # noqa: E402
from lifemate.prompt import PromptBuilder  # noqa: E402

PLACEHOLDER = "anh ơi đặt giúp em lịch họp lúc ba giờ chiều mai với chị Lan ở phòng họp tầng hai nhé"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-prompt-tokens", type=int, default=12000)
    parser.add_argument("--nbest", type=int, default=3)
    parser.add_argument("--no-thinking-kwarg", action="store_true", help="do not pass enable_thinking=False")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    kwargs = {} if args.no_thinking_kwarg else {"enable_thinking": False}

    def count(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    split = Split.load(args.data)
    builder = PromptBuilder(Catalog.load(split.catalog_path))
    full, final, trims = [], [], Counter()
    for s in split.samples:
        hist = {t.index: (t.reference or PLACEHOLDER) for t in user_turns(s) if not t.is_final}
        nbest = [s.get("audio_text") or PLACEHOLDER] * args.nbest
        full.append(count(builder.build(s, hist, nbest).messages()))
        conv, trim = builder.build_within_budget(s, hist, nbest, count, args.max_prompt_tokens)
        final.append(count(conv.messages()))
        trims[(bool(trim.short_apps), trim.shrink_before > 0, trim.drop_text_before > 0, trim.nbest)] += 1

    def q(values, p):
        values = sorted(values)
        return values[min(len(values) - 1, int(p * len(values)))]

    for name, values in (("untrimmed", full), ("after budget", final)):
        print(f"{name}: min {min(values)}  median {q(values, .5)}  p95 {q(values, .95)}  p99 {q(values, .99)}  "
              f"max {max(values)}")
    print("over budget before trimming:", sum(v > args.max_prompt_tokens for v in full), "of", len(full))
    print("trim states (short_apps, shrink, drop_text, nbest):", dict(trims))


if __name__ == "__main__":
    main()
