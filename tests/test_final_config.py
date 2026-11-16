"""scripts/make_final_config.py: the image's config bakes in model folders and adapters. Invented folders."""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from make_final_config import lora_rank, main  # noqa: E402

from lifemate.config import DEFAULT_RULES, load_config  # noqa: E402

BASE = {"name": "system_a_ft", "asr": {"kind": "phowhisper", "args": {"model": "/content/models/x-ft", "num_beams": 5},
                                       "nbest": 3, "bias_terms": 10, "history_bias": True},
        "llm": {"kind": "vllm", "args": {"model": "Qwen/Qwen3.5-4B", "max_model_len": 16384}}}


def _adapter(root: Path, name: str, rank: int) -> None:
    (root / "adapters" / name).mkdir(parents=True)
    (root / "adapters" / name / "adapter_config.json").write_text(json.dumps({"r": rank}))


def test_one_adapter(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(BASE))
    _adapter(tmp_path, "pick", 64)
    out = tmp_path / "final.yaml"
    main(["--base", str(base), "--root", "/code/saved_models", "--rank-from", str(tmp_path), "--adapter", "adapters/pick",
          "--out", str(out)])
    cfg = load_config(out)
    assert cfg.asr.args["model"] == "/code/saved_models/PhoWhisper-large-ft" and cfg.asr.nbest == 3 and cfg.asr.history_bias
    assert cfg.llm.args["model"] == "/code/saved_models/Qwen3.5-4B" and cfg.llm.args["max_model_len"] == 16384
    assert cfg.llm.args["adapters"] == {"executor": "/code/saved_models/adapters/pick"}
    assert cfg.llm.args["roles"] == {"executor": "executor", "plan": "executor"}
    assert cfg.llm.args["max_lora_rank"] == 64 and cfg.agent.candidates == 1
    assert cfg.agent.rules == list(DEFAULT_RULES)


def test_ensemble_and_overrides(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(BASE))
    _adapter(tmp_path, "a", 64)
    _adapter(tmp_path, "b", 128)
    out = tmp_path / "final.yaml"
    main(["--base", str(base), "--root", str(tmp_path), "--adapter", "adapters/a", "--adapter", "adapters/b",
          "--set", "runtime.sample_seconds=24", "--out", str(out)])
    cfg = load_config(out)
    assert cfg.llm.args["roles"] == {"executor": ["m0", "m1"], "plan": "m0"}
    assert cfg.llm.args["max_lora_rank"] == 128 and cfg.agent.candidates == 2 and cfg.runtime.sample_seconds == 24


def test_rank_rounding(tmp_path):
    _adapter(tmp_path, "r", 96)
    assert lora_rank(tmp_path / "adapters" / "r") == 128
