"""SFT trajectories from the gold calls of the train split (training/trajectories.py).

Each sample is replayed through the real agent by an oracle that emits the gold calls, so the prompt, the tool
results and the action texts are those of inference. Transcripts come from the cross-fitted recogniser cache
(--cache, notebook 01 section 4: no sample was heard by the recogniser that transcribes it) and, with --reference,
from the reference transcripts as well (one more trajectory per sample). A replay that does not reach the gold
state is dropped and counted.

The dev ids are refused: dev stays out of every training set, and so does a synthetic sample made from a dev sample
(its source_id). The one exception is --final-fit: the last fit of a chosen model on all labelled requests, after
which dev can no longer judge that model. A synthetic split (scripts/make_synth.py) is read like train; its transcripts are looked up by id,
then by source_id, so the source split's cache can be passed as --cache.

    python scripts/build_sft.py --data /content/data/train --config runs/asr_choice/system_a_asr.yaml \
        --ids eval/splits/train_fit.txt --cache runs/asr_cache/train_system_a_phowhisper_ft_bias10.jsonl \
        --reference --out runs/sft/gold.jsonl --set plan.enabled=true
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr import GoldASR, Transcripts, transcribe_sample  # noqa: E402
from lifemate.config import load_config  # noqa: E402
from lifemate.io.dataset import Split, read_jsonl  # noqa: E402
from lifemate.runtime.pipeline import Agent  # noqa: E402
from lifemate.scoring.scorer import Scorer  # noqa: E402
from lifemate.training.trajectories import gold_trajectory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_ids(path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def refuse_dev(samples: list[dict], dev: set[str], final_fit: bool = False) -> None:
    """Stop when a dev sample (or a copy made from one) would be trained on, unless this is the final fit."""
    leaked = [s["id"] for s in samples if s["id"] in dev or s.get("source_id") in dev]
    if leaked and final_fit:
        print(f"final fit: {len(leaked)} dev samples are trained on; dev no longer judges the model made from this file")
        return
    assert not leaked, f"dev samples must not be used for training, e.g. {leaked[:3]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ids", default=None,
                        help="sample ids (all samples when left out); a synthetic sample is also selected by its source_id")
    parser.add_argument("--cache", default=None, help="transcript cache of the split (eval/cache_asr.py)")
    parser.add_argument("--reference", action="store_true", help="also replay on the reference transcripts")
    parser.add_argument("--keep-guard", action="store_true",
                        help="keep the guard on (off by default: gold calls need no feedback)")
    parser.add_argument("--tokenizer", default=None,
                        help="model folder: count prompt tokens with its tokenizer, as the serving backend does")
    parser.add_argument("--final-fit", action="store_true",
                        help="allow dev samples: the last fit on all labelled requests (dev cannot judge that model)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    overrides = list(args.set) + ["llm.kind=oracle", "runtime.log_dir=null"]
    if not args.keep_guard:
        overrides.append("guard.enabled=false")
    config = load_config(args.config, overrides)
    split = Split.load(args.data)
    dev = set(read_ids(ROOT / "eval/splits/train_dev.txt"))
    if args.ids:
        ids = set(read_ids(args.ids))
        samples = [s for s in split.samples if s["id"] in ids or s.get("source_id") in ids]
    else:
        samples = list(split.samples)
    refuse_dev(samples, dev, args.final_fit)
    sources = []
    if args.cache:
        cache = {r["id"]: r for r in read_jsonl(args.cache)}

        def cached(s):
            return cache.get(s["id"]) or cache.get(s.get("source_id"))
        missing = [s["id"] for s in samples if cached(s) is None]
        assert not missing, f"{len(missing)} samples are not in the cache, e.g. {missing[:3]}"
        sources.append(("asr", lambda s: Transcripts(final_nbest=cached(s)["final_nbest"] or [""],
                                                     history={int(k): v for k, v in cached(s)["history"].items()})))
    if args.reference or not sources:
        sources.append(("reference", lambda s: transcribe_sample(GoldASR(s), split, s, nbest=1)))

    count_tokens = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        from lifemate.llm.chat import ChatRenderer
        llm_args = config.llm.args
        template = Path(llm_args["chat_template"]).read_text() if llm_args.get("chat_template") else None
        renderer = ChatRenderer(AutoTokenizer.from_pretrained(args.tokenizer),
                                llm_args.get("chat_template_kwargs", {"enable_thinking": False}), template,
                                llm_args.get("render", "template"))
        count_tokens = renderer.count_tokens
    agent = Agent(config, split, None)
    scorer = Scorer(agent.zaic, agent.catalog)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    targets = Counter()
    tmp = out.with_name(out.name + ".partial")   # renamed when complete: an interrupted run leaves no file that looks done
    with open(tmp, "w", encoding="utf-8") as f:
        for name, get in sources:
            for s in samples:
                row, record = gold_trajectory(agent, scorer, s, get(s), name, count_tokens)
                if row is None:
                    counts[f"{name}: dropped" + (" (error)" if "error" in record else "")] += 1
                    continue
                counts[f"{name}: kept"] += 1
                targets[len(row["targets"])] += 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")
    print("actions per trajectory:", dict(sorted(targets.items())))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
