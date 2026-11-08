"""Round 16, part 2 (GPU, H100): the teacher writes the thought (and, where a value is computed, the helper call) of
every job of scripts/thought_jobs.py. Only for building training data; the teacher is never used at inference.

    python scripts/teacher_thoughts.py --jobs runs/round16/thoughts/jobs.jsonl \
        --out runs/round16/thoughts/teacher.jsonl --model /content/models/Qwen3-32B-FP8

Greedy decoding with the answer constrained to the JSON of lifemate/training/thoughts.py TEACHER_SCHEMA, thinking
mode off (the action is given, the teacher only explains it). Results are appended in chunks, so a stopped run
continues with the jobs that have no answer yet.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.training.thoughts import TEACHER_SCHEMA, parse_teacher  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--chunk", type=int, default=2000, help="jobs per generate call (written after each)")
    parser.add_argument("--limit", type=int, default=0, help="first N jobs only")
    parser.add_argument("--sample", type=int, default=0,
                        help="N random jobs (a pilot: jobs.jsonl is in mixture order, so its head is one source only)")
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--thinking", action="store_true",
                        help="Qwen3 thinking mode: the teacher reasons first (sampling 0.6 / 0.95 / top-k 20, the "
                             "model card's setting for thinking), then answers; the JSON after </think> is parsed "
                             "(no grammar, it would also constrain the reasoning)")
    parser.add_argument("--thinking-tokens", type=int, default=3072)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    jobs = [json.loads(x) for x in Path(args.jobs).read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.sample:
        jobs = random.Random(args.seed).sample(jobs, min(args.sample, len(jobs)))
    if args.limit:
        jobs = jobs[: args.limit]
    out = Path(args.out)
    done = set()
    if out.is_file():
        done = {json.loads(x)["key"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()}
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{len(jobs)} jobs, {len(done)} answered, {len(todo)} to do", flush=True)
    if not todo:
        return

    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              seed=args.seed, enable_prefix_caching=True,
              structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True})
    tok = llm.get_tokenizer()
    if args.thinking:
        params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.thinking_tokens + args.max_tokens,
                                seed=args.seed)
    else:
        common = dict(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)
        try:
            from vllm.sampling_params import StructuredOutputsParams
            params = SamplingParams(**common, structured_outputs=StructuredOutputsParams(json=TEACHER_SCHEMA))
        except ImportError:  # older vLLM
            from vllm.sampling_params import GuidedDecodingParams
            params = SamplingParams(**common, guided_decoding=GuidedDecodingParams(json=TEACHER_SCHEMA))

    def render(messages):
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=args.thinking)
        except TypeError:  # a template without the switch
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def answer_text(raw: str) -> str:
        """The final answer: what follows the reasoning (nothing when the reasoning did not finish)."""
        if not args.thinking:
            return raw
        return raw.split("</think>", 1)[1] if "</think>" in raw else ""

    limit = args.max_model_len - params.max_tokens - 16
    t0, n, bad = time.monotonic(), 0, 0
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start:start + args.chunk]
        prompts, keep = [], []
        for job in chunk:
            text = render(job["messages"])
            if len(tok(text)["input_ids"]) > limit:
                bad += 1
                continue
            prompts.append(text)
            keep.append(job)
        outputs = llm.generate(prompts, params)
        with out.open("a", encoding="utf-8") as f:
            for job, o in zip(keep, outputs):
                raw = o.outputs[0].text
                final = answer_text(raw)
                parsed = parse_teacher(final)
                bad += parsed is None
                f.write(json.dumps({"key": job["key"], "kind": job["kind"], "raw": final,
                                    "thinking_chars": len(raw) - len(final), **(parsed or {})},
                                   ensure_ascii=False) + "\n")
        n += len(chunk)
        rate = n / max(1e-9, time.monotonic() - t0)
        print(f"{n}/{len(todo)} jobs, {bad} unusable, {rate:.1f} jobs/s, eta {(len(todo) - n) / max(rate, 1e-9) / 60:.0f} min",
              flush=True)


if __name__ == "__main__":
    main()
