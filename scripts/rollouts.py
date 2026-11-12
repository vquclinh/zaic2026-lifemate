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
only {"id", "split", "source_id", "rollout", "seed", "score", "calls", "measure": true} per rollout, without the
conversation, so the rows cannot become training data (eval/ceiling.py and the GRPO gate read them).

Several splits in one run (round 9, GRPO: real requests and renamed worlds share one engine): --data and --ids take
one value per split, in the same order. --sampled (GRPO, training/grpo.py) also records every decode call of a
rollout (text, token ids, the engine's log-probability), so the trainer can check that it trains on exactly the
tokens the policy sampled. A rollout that failed with an error is marked "error": true.

The rule families (agent/rules.py, round 12 on) are off unless --keep-rules: rollouts sample the policy itself.

--unlabelled (round 25, pseudo labels: scripts/pseudo_labels.py) runs on a split without labels (the public test): no
score is computed (score, f1 and hash_ok are null). Every row carries the answer's state_hash, so answers can be
compared with each other the way the metric compares an answer with the gold.

--real-half a|b (round 28, two-half swap) lets training rollouts be of the dev / unseen requests of that half, and
refuses every measuring request outside it.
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
from lifemate.training.grpo import MEASURE_SPLITS, read_ids, real_half_ids  # noqa: E402
from lifemate.training.trajectories import trajectory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class _NoScore:
    """The score of a rollout on a split without labels."""
    score = f1 = hash_ok = None

    @staticmethod
    def to_dict() -> dict:
        return {"score": None, "f1": None, "hash_ok": None}


NO_SCORE = _NoScore()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help="split folder(s)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ids", nargs="+", required=True, help="one ids file per split folder")
    parser.add_argument("--cache", default=None, help="transcript cache; reference transcripts without it")
    parser.add_argument("--k", type=int, default=4, help="rollouts per sample")
    parser.add_argument("--workers", type=int, default=64, help="agent loops running at once")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", required=True)
    parser.add_argument("--measure", action="store_true",
                        help="measurement only: dev/unseen ids allowed, rows carry scores and calls, no conversation")
    parser.add_argument("--sampled", action="store_true",
                        help="record every decode call (text, token ids, log-probability) in the row (GRPO)")
    parser.add_argument("--keep-rules", action="store_true",
                        help="keep the rule families of agent/rules.py (off by default: they rewrite the policy's "
                             "actions, which GRPO cannot train on and which do not line up with the decode calls)")
    parser.add_argument("--unlabelled", action="store_true",
                        help="a split without labels (public test): rows carry no score (pseudo labels, round 25)")
    parser.add_argument("--real-half", choices=("a", "b", "all"), default=None,
                        help="round 28: training rollouts may be of the measuring requests of this half of the "
                             "two-half swap (training/grpo.py, real_half_ids)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    if len(args.data) != len(args.ids):
        parser.error("give one --ids file per --data folder")
    if args.measure and args.sampled:
        parser.error("--sampled keeps the conversation's decode calls; measurement rows carry none")

    config = load_config(args.config, list(args.set) + [
        "llm.args.greedy_first=false", f"llm.args.temperature={args.temperature}", "runtime.log_dir=null",
        "agent.candidates=1", "agent.adaptive=false", "verifier.enabled=false", "plan.candidates=1",
        "plan.ask_threshold=null"] + ([] if args.keep_rules else ["agent.rules=[]"]))
    splits = [Split.load(d) for d in args.data]
    if len({sp.name for sp in splits}) != len(splits):
        parser.error("the split folders must have different split names")
    dev = {x.strip() for x in (ROOT / "eval/splits/train_dev.txt").read_text().splitlines() if x.strip()}
    half = real_half_ids(args.real_half, ROOT / "eval/splits")
    if half:  # with a half, nothing measured outside it: unseen ids too (without one they stay as before)
        dev = set().union(*(read_ids(ROOT / "eval/splits" / name) for name in MEASURE_SPLITS)) - half
    samples = []  # (split index, sample)
    for si, (split, ids_path) in enumerate(zip(splits, args.ids)):
        ids = {x.strip() for x in Path(ids_path).read_text().splitlines() if x.strip()}
        chosen = [s for s in split.samples if s["id"] in ids or s.get("source_id") in ids]  # synthetic: by source
        samples += [(si, s) for s in chosen]
        print(f"{split.name}: {len(chosen)} requests", flush=True)
    if not args.measure:
        assert not [s for _, s in samples if s["id"] in dev or s.get("source_id") in dev], \
            "dev ids must not be used for training"
    cache = {r["id"]: r for r in read_jsonl(args.cache)} if args.cache else None
    source = "asr" if cache else "reference"

    def transcripts(split, s):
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
        si, s, k = job
        if not hasattr(local, "agents"):
            local.agents = {}
        if si not in local.agents:  # one agent per worker thread and split (the split holds the apps and the runtime)
            agent = Agent(config, splits[si], None)
            agent.keep_messages = not args.measure
            local.agents[si] = (agent, Scorer(agent.zaic, agent.catalog))
        agent, scorer = local.agents[si]
        seed = args.seed * 1_000_003 + zlib.crc32(s["id"].encode()) % 100_000 * 101 + k
        agent.llm = ThreadLLM(batcher, seed, keep_samples=args.sampled)
        batcher.enter()
        try:
            line, record = agent.answer(s, transcripts(splits[si], s))
        finally:
            batcher.leave()
        score = NO_SCORE if args.unlabelled else scorer.score(s, line["tool_calls"], line["state_hash"])
        where = {"split": splits[si].name, "source_id": s.get("source_id"), "state_hash": line["state_hash"]}
        if args.measure:
            row = {"id": s["id"], **where, "rollout": k, "seed": seed, "score": score.to_dict(),
                   "calls": line["tool_calls"], "measure": True}
        else:
            row = trajectory(s, record, score, "rollout", source, config.plan.enabled, rollout=k, seed=seed,
                             stop_trace=[st.get("kind") for st in record.get("trace", {}).get("steps", [])], **where)
            if row is not None and args.sampled:
                row["sampled"] = agent.llm.samples
        if row is not None and "error" in record:
            row["error"] = True
        with write_lock:
            scores.append(score.score or 0.0)
            by_id.setdefault(s["id"], []).append(score.score or 0.0)
            counts["error" if "error" in record else ("kept" if row else "empty")] += 1
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n = len(scores)
            if n % 200 == 0:
                print(f"{n}/{len(samples) * args.k} rollouts, mean score {sum(scores) / n:.4f}, "
                      f"{n / (time.monotonic() - t0):.1f}/s, {batcher.requests / max(1, batcher.calls):.1f} "
                      "requests per engine call", flush=True)

    jobs = [(si, s, k) for si, s in samples for k in range(args.k)]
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
