"""Sampled rollouts of the agent on train samples, each scored with the competition metric (training data for
RSFT, DPO and the verifier: scripts/build_preferences.py).

Every rollout runs the real agent (prompt, grammar, guard, one ToolEnv session) with sampled decoding: candidate 0
is sampled too (llm.args.greedy_first=false) and each rollout has its own seed. Rollouts of many samples run in
threads and share batched vLLM calls (training/batching.py). Reward = 1[state hash] x F1, the leaderboard score.

    python scripts/rollouts.py --data /content/data/train --config runs/asr_choice/system_a_asr.yaml \
        --ids eval/splits/train_fit.txt --cache runs/asr_cache/train_system_a_phowhisper_ft_bias10.jsonl \
        --k 4 --out runs/rollouts/sft1.jsonl --set llm.args.adapters={executor:/content/adapters/executor_sft} \
        llm.args.roles={executor:executor,plan:executor} llm.args.render=incremental plan.enabled=true

--measure (round 8: how much a selector could gain on dev and unseen) allows measurement ids (dev, unseen) and writes
only {"id", "rollout", "seed", "score", "calls", "measure": true} per rollout, without the conversation, so the rows
cannot become training data (eval/ceiling.py reads them).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr import GoldASR, Transcripts, transcribe_sample  # noqa: E402
from lifemate.config import load_config  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.runtime.pipeline import Agent, build_llm  # noqa: E402
from lifemate.scoring.scorer import Scorer  # noqa: E402
from lifemate.training.batching import Batcher, ThreadLLM  # noqa: E402
from lifemate.training.trajectories import trajectory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ids", required=True)
    parser.add_argument("--cache", default=None, help="transcript cache; reference transcripts without it")
    parser.add_argument("--k", type=int, default=4, help="rollouts per sample")
    parser.add_argument("--workers", type=int, default=64, help="agent loops running at once")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", required=True)
    parser.add_argument("--measure", action="store_true",
                        help="measurement only: dev/unseen ids allowed, rows carry scores and calls, no conversation")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    config = load_config(args.config, list(args.set) + [
        "llm.args.greedy_first=false", f"llm.args.temperature={args.temperature}", "runtime.log_dir=null",
        "agent.candidates=1", "agent.adaptive=false", "verifier.enabled=false", "plan.candidates=1"])
    split = Split.load(args.data)
    ids = {x.strip() for x in Path(args.ids).read_text().splitlines() if x.strip()}
    dev = {x.strip() for x in (ROOT / "eval/splits/train_dev.txt").read_text().splitlines() if x.strip()}
    samples = [s for s in split.samples if s["id"] in ids or s.get("source_id") in ids]  # synthetic: by source
    if not args.measure:
        assert not [s for s in samples if s["id"] in dev or s.get("source_id") in dev], \
            "dev ids must not be used for training"
    cache = {r["id"]: r for r in read_jsonl(args.cache)} if args.cache else None
    source = "asr" if cache else "reference"

    def transcripts(s):
        if cache is None:
            return transcribe_sample(GoldASR(s), split, s, nbest=1)
        row = cache.get(s["id"]) or cache[s["source_id"]]
        return Transcripts(final_nbest=row["final_nbest"] or [""],
                           history={int(k): v for k, v in row["history"].items()})

    backend = build_llm(config)
    batcher = Batcher(backend)
    local = threading.local()
    write_lock = threading.Lock()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts, scores, by_id = Counter(), [], {}
    t0 = time.monotonic()

    def run(job):
        s, k = job
        if not hasattr(local, "agent"):
            local.agent = Agent(config, split, None)
            local.agent.keep_messages = not args.measure
            local.scorer = Scorer(local.agent.zaic, local.agent.catalog)
        agent = local.agent
        seed = args.seed * 1_000_003 + zlib.crc32(s["id"].encode()) % 100_000 * 101 + k
        agent.llm = ThreadLLM(batcher, seed)
        batcher.enter()
        try:
            line, record = agent.answer(s, transcripts(s))
        finally:
            batcher.leave()
        score = local.scorer.score(s, line["tool_calls"], line["state_hash"])
        if args.measure:
            row = {"id": s["id"], "rollout": k, "seed": seed, "score": score.to_dict(), "calls": line["tool_calls"],
                   "measure": True}
        else:
            row = trajectory(s, record, score, "rollout", source, config.plan.enabled, rollout=k, seed=seed,
                             stop_trace=[st.get("kind") for st in record.get("trace", {}).get("steps", [])])
        with write_lock:
            scores.append(score.score)
            by_id.setdefault(s["id"], []).append(score.score)
            counts["error" if "error" in record else ("kept" if row else "empty")] += 1
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n = len(scores)
            if n % 200 == 0:
                print(f"{n}/{len(samples) * args.k} rollouts, mean score {sum(scores) / n:.4f}, "
                      f"{n / (time.monotonic() - t0):.1f}/s, {batcher.requests / max(1, batcher.calls):.1f} "
                      "requests per engine call", flush=True)

    jobs = [(s, k) for s in samples for k in range(args.k)]
    with open(out, "w", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for _ in pool.map(run, jobs):
            pass
    batcher.close()
    print(dict(counts))
    print(f"mean score {sum(scores) / max(1, len(scores)):.4f}; samples with at least one perfect rollout "
          f"{sum(1 for v in by_id.values() if max(v) == 1.0)}/{len(by_id)}; all perfect "
          f"{sum(1 for v in by_id.values() if min(v) == 1.0)}; time {time.monotonic() - t0:.0f}s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
