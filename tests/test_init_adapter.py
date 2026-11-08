"""--init-adapter must load an adapter exported for vLLM (scripts/train_lora.py, load_init_adapter): a tiny Qwen3.5
text model, a LoRA adapter saved and renamed to the multimodal checkpoint's names, then loaded again."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _train_lora():
    spec = importlib.util.spec_from_file_location("train_lora", ROOT / "scripts/train_lora.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exported_adapter_loads_back(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from safetensors.torch import load_file, save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    tl = _train_lora()
    torch.manual_seed(0)
    try:  # (the real check is in load_init_adapter itself, at every training start; this one needs a tiny model)
        config = Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                   num_key_value_heads=1, head_dim=16, linear_num_value_heads=2, linear_num_key_heads=1,
                                   linear_key_head_dim=16, linear_value_head_dim=16, layer_types=["linear_attention", "full_attention"])
        base = qwen.Qwen3_5ForCausalLM(config)
    except Exception as e:  # another transformers version with other config fields
        pytest.skip(f"tiny Qwen3.5 model not built: {e}")
    weights = {k: v.clone() for k, v in base.state_dict().items()}
    checkpoint = tmp_path / "checkpoint"  # the base checkpoint as Qwen3.5 ships it: model.language_model.layers.N
    checkpoint.mkdir()
    save_file({"model.language_model." + k[len("model."):] if k.startswith("model.") else k: v.contiguous()
               for k, v in weights.items()}, str(checkpoint / "model.safetensors"))
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules=tl.target_regex(False), task_type="CAUSAL_LM"))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data.normal_()
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    assert tl.export_for_vllm(adapter, checkpoint)["nested_names"]

    fresh = qwen.Qwen3_5ForCausalLM(config)
    fresh.load_state_dict(weights)
    loaded = tl.load_init_adapter(fresh, str(adapter))
    # no forward pass: the fast linear-attention kernels of the training runtime need CUDA tensors
    trained = {n: p for n, p in model.named_parameters() if "lora_" in n}
    restored = {n: p for n, p in loaded.named_parameters() if "lora_" in n}
    assert trained and trained.keys() == restored.keys()
    assert all(torch.equal(trained[n].detach(), restored[n].detach()) for n in trained)
    assert all(p.requires_grad for p in restored.values())

    broken = load_file(str(adapter / "adapter_model.safetensors"))
    save_file({k.replace("layers.0.", "layers.7."): v for k, v in broken.items()}, str(adapter / "adapter_model.safetensors"))
    with pytest.raises(SystemExit, match="did not load"):
        tl.load_init_adapter(qwen.Qwen3_5ForCausalLM(config), str(adapter))
