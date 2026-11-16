"""Vote confidence, LoRA roles in the config, and the recogniser choice (eval/choose_asr.py)."""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from lifemate.agent.select import majority_confidence
from lifemate.config import load_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import choose_asr  # noqa: E402


def test_majority_confidence():
    assert majority_confidence(3, 0) == 15 / 16  # three agreeing candidates pass a 0.9 threshold
    assert majority_confidence(2, 1) == 11 / 16
    assert majority_confidence(5, 1) > 0.9 > majority_confidence(4, 2)


def test_config_lora_roles():
    config = load_config(None, ["llm.args.roles={executor: e1, plan: e1}", "agent.candidates=5"])
    assert config.llm.args["roles"] == {"executor": "e1", "plan": "e1"} and config.agent.candidates == 5


def test_choose_asr_picks_lowest_final_wer(tmp_path):
    root = ROOT
    table = ("| variant | turns | WER | CER | final WER | final oracle WER (N-best) | s / turn |\n|---|---|---|---|---|---|---|\n"
             "| qwen3_asr_vi_bias10 | 709 | 0.33 | 0.23 | 0.10 | 0.29 | 0.8 |\n"
             "| phowhisper_large | 709 | 0.27 | 0.18 | 0.2510 | 0.25 | 1.9 |\n"
             "| phowhisper_large_bias10 | 709 | 0.26 | 0.17 | 0.2452 | 0.24 | 1.9 |\n")
    (tmp_path / "asr_summary.md").write_text(table)
    out = tmp_path / "cfg.yaml"
    subprocess.run([sys.executable, str(root / "eval" / "choose_asr.py"), str(tmp_path / "asr_summary.md"),
                    "--out", str(out)], check=True, capture_output=True)
    config = yaml.safe_load(out.read_text())
    assert config["name"] == "system_a_phowhisper_large_bias10"  # Qwen3-ASR rows are not candidates for System A
    assert config["asr"]["bias_terms"] == 10 and config["asr"]["history_bias"] and config["asr"]["args"]["use_prompt"]
    assert load_config(out).llm.kind == "vllm"


def _old_config(**changes):
    """A config as an older version of the repo wrote it: the base, a recogniser, and switches of removed features."""
    old = yaml.safe_load((ROOT / "configs" / "system_a.yaml").read_text())
    old["name"] = "system_a_phowhisper_ft_bias10"
    old["asr"]["args"]["model"] = "/content/models/PhoWhisper-large-ft"
    old["grammar"].update(thought=0, id_constraint=False)
    old["guard"].update(check_grounding=False, snap=False, snap_ratio=0.85)
    old["agent"].update(tie_break="greedy", adaptive=False, adaptive_first=3)
    old["plan"].update(candidates=1, stop_on_none=False)
    old["verifier"] = {"enabled": False, "below": 0.9, "top": 3}
    for key, value in changes.items():
        section, name = key.split("__")
        old[section][name] = value
    return old


def test_rebase_keeps_the_recogniser_and_drops_switches_that_were_off():
    base = yaml.safe_load((ROOT / "configs" / "system_a.yaml").read_text())
    new = choose_asr.rebase(_old_config(), base)
    assert new["asr"]["args"]["model"] == "/content/models/PhoWhisper-large-ft"
    assert new["name"] == "system_a_phowhisper_ft_bias10"
    assert {k: v for k, v in new.items() if k not in ("asr", "name")} == \
        {k: v for k, v in base.items() if k not in ("asr", "name")}


@pytest.mark.parametrize("changes", [{"guard__snap": True}, {"agent__adaptive": True}, {"plan__candidates": 3},
                                     {"agent__max_steps": 12}, {"agent__mystery": 1}])
def test_rebase_refuses_another_system(changes):
    base = yaml.safe_load((ROOT / "configs" / "system_a.yaml").read_text())
    with pytest.raises(SystemExit):
        choose_asr.rebase(_old_config(**changes), base)
