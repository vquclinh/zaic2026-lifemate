"""scripts/soup_adapters.py: the soup's change of every weight is exactly the weighted sum of the adapters' changes."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("soup_adapters", ROOT / "scripts/soup_adapters.py")
soup_adapters = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soup_adapters)

MODULES = {"base_model.model.model.layers.0.self_attn.q_proj": (16, 24),
           "base_model.model.model.layers.0.mlp.down_proj": (24, 16)}


def _adapter(path: Path, r: int, alpha: int, seed: int, modules=MODULES, rslora=False) -> dict:
    g = torch.Generator().manual_seed(seed)
    weights = {}
    for m, (n_in, n_out) in modules.items():
        weights[f"{m}.lora_A.weight"] = torch.randn(r, n_in, generator=g)
        weights[f"{m}.lora_B.weight"] = torch.randn(n_out, r, generator=g)
    path.mkdir(parents=True)
    safetensors.save_file(weights, str(path / "adapter_model.safetensors"))
    config = {"r": r, "lora_alpha": alpha, "use_rslora": rslora, "base_model_name_or_path": "/m/Qwen3.5-4B",
              "target_modules": sorted({m.rsplit(".", 1)[-1] for m in modules}), "peft_type": "LORA"}
    (path / "adapter_config.json").write_text(json.dumps(config))
    return weights


def _delta(weights: dict, module: str, s: float):
    return s * weights[f"{module}.lora_B.weight"] @ weights[f"{module}.lora_A.weight"]


def test_soup_is_the_exact_weighted_sum(tmp_path):
    w2 = _adapter(tmp_path / "sft2", r=4, alpha=8, seed=1)
    w3 = _adapter(tmp_path / "sft3", r=4, alpha=8, seed=2)
    info = soup_adapters.soup([tmp_path / "sft2", tmp_path / "sft3"], [0.3, 0.7], tmp_path / "soup")
    assert info["rank"] == 8 and info["modules"] == 2
    out = safetensors.load_file(str(tmp_path / "soup/adapter_model.safetensors"))
    config = json.loads((tmp_path / "soup/adapter_config.json").read_text())
    s = soup_adapters.scaling(config)
    assert config["r"] == 8 and s == 1.0
    for m in MODULES:
        want = 0.3 * _delta(w2, m, 2.0) + 0.7 * _delta(w3, m, 2.0)
        assert torch.allclose(_delta(out, m, s), want, atol=1e-5)


def test_weights_one_and_zero_give_back_one_adapter(tmp_path):
    w2 = _adapter(tmp_path / "a", r=4, alpha=8, seed=1)
    _adapter(tmp_path / "b", r=4, alpha=8, seed=2)
    soup_adapters.soup([tmp_path / "a", tmp_path / "b"], [1.0, 0.0], tmp_path / "soup")
    out = safetensors.load_file(str(tmp_path / "soup/adapter_model.safetensors"))
    for m in MODULES:
        assert torch.allclose(_delta(out, m, 1.0), _delta(w2, m, 2.0), atol=1e-5)


def test_different_ranks_rslora_and_a_module_of_one_adapter_only(tmp_path):
    w2 = _adapter(tmp_path / "a", r=4, alpha=8, seed=1)
    extra = {"base_model.model.model.layers.1.mlp.up_proj": (16, 32)}
    w3 = _adapter(tmp_path / "b", r=2, alpha=4, seed=3, modules={**MODULES, **extra}, rslora=True)
    info = soup_adapters.soup([tmp_path / "a", tmp_path / "b"], [0.5, 0.5], tmp_path / "soup")
    assert info["rank"] == 6 and info["modules"] == 3
    out = safetensors.load_file(str(tmp_path / "soup/adapter_model.safetensors"))
    s3 = 4 / 2 ** 0.5
    m = next(iter(extra))
    assert torch.allclose(_delta(out, m, 1.0), 0.5 * _delta(w3, m, s3), atol=1e-5)
    for m in MODULES:
        assert torch.allclose(_delta(out, m, 1.0), 0.5 * _delta(w2, m, 2.0) + 0.5 * _delta(w3, m, s3), atol=1e-5)


def test_refuses_adapters_it_cannot_combine(tmp_path):
    _adapter(tmp_path / "a", r=4, alpha=8, seed=1)
    _adapter(tmp_path / "b", r=4, alpha=8, seed=2)
    config = json.loads((tmp_path / "b/adapter_config.json").read_text())
    (tmp_path / "b/adapter_config.json").write_text(json.dumps(dict(config, use_dora=True)))
    with pytest.raises(SystemExit):
        soup_adapters.soup([tmp_path / "a", tmp_path / "b"], [0.5, 0.5], tmp_path / "soup")
