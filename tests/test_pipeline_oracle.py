"""End-to-end plumbing on train: gold transcripts + gold calls through prompt, guard, loop and scorer = 1.0."""
from conftest import needs_data

from lifemate.config import load_config
from lifemate.runtime.pipeline import run_split
from lifemate.scoring.evaluate import evaluate


@needs_data
def test_gold_scores_one(train):
    split, catalog, zaic = train
    lines = [{"id": s["id"], "tool_calls": s["label"]["tool_calls"]} for s in split.samples]
    assert evaluate(split, lines)["summary"]["score"] == 1.0


@needs_data
def test_oracle_pipeline_on_dev(train, dev_ids, tmp_path):
    split, _, _ = train
    # agent.rules=[]: the plumbing bound is measured without the rule layer, which changes a few gold answers on
    # purpose (round 12: 4 of 1,171 fit answers; one dev answer, checked below)
    config = load_config(None, ["asr.kind=gold", "llm.kind=oracle", "runtime.log_dir=null",
                                "runtime.sample_seconds=null", "agent.rules=[]"])
    lines = run_split(config, split.split_dir, tmp_path / "sub.jsonl", dev_ids)
    assert [line["id"] for line in lines] == dev_ids
    result = evaluate(split, lines, dev_ids)
    assert result["summary"]["score"] == 1.0
    ruled = run_split(load_config(None, ["asr.kind=gold", "llm.kind=oracle", "runtime.log_dir=null",
                                         "runtime.sample_seconds=null"]), split.split_dir, tmp_path / "r.jsonl", dev_ids)
    assert evaluate(split, ruled, dev_ids)["summary"]["score"] >= 0.99
