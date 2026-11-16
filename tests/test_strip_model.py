"""scripts/strip_model.py: the copy keeps every language-model tensor bit for bit and nothing of the left-out parts."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import strip_model  # noqa: E402


def _checkpoint(folder: Path) -> dict:
    folder.mkdir()
    g = torch.Generator().manual_seed(0)
    one = {"model.language_model.embed_tokens.weight": torch.randn(8, 4, generator=g).to(torch.bfloat16),
           "model.visual.blocks.0.attn.weight": torch.randn(3, 3, generator=g).to(torch.bfloat16)}
    two = {"model.language_model.layers.0.mlp.weight": torch.randn(4, 4, generator=g).to(torch.bfloat16),
           "mtp.fc.weight": torch.randn(2, 4, generator=g).to(torch.bfloat16),
           "lm_head.weight": torch.randn(8, 4, generator=g).to(torch.bfloat16)}
    save_file(one, str(folder / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
    save_file(two, str(folder / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    (folder / "config.json").write_text('{"architectures": ["Qwen3_5ForConditionalGeneration"]}')
    (folder / ".download_complete").write_text("")
    return {**one, **two}


def _read(folder: Path) -> dict:
    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as fh:
            out.update({n: fh.get_tensor(n) for n in fh.keys()})
    return out


def test_strip_keeps_the_language_model_only(tmp_path):
    src, dst = tmp_path / "full", tmp_path / "text"
    full = _checkpoint(src)
    out = strip_model.strip(src, dst)
    got = _read(dst)
    assert set(got) == {"model.language_model.embed_tokens.weight", "model.language_model.layers.0.mlp.weight",
                        "lm_head.weight"}
    assert all(torch.equal(got[n], full[n]) and got[n].dtype == torch.bfloat16 for n in got)
    assert out == {"kept": 32 + 16 + 32, "dropped": 9 + 8, "tensors": 3}
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["lm_head.weight"] == "model-00002-of-00002.safetensors"
    assert index["metadata"]["total_size"] == 2 * 80
    assert (dst / "config.json").read_text() == (src / "config.json").read_text()
    assert (dst / ".strip_complete").is_file() and not (dst / ".download_complete").exists()


def test_param_count_of_the_copy_matches(tmp_path):
    src, dst = tmp_path / "full", tmp_path / "text"
    _checkpoint(src)
    strip_model.strip(src, dst)
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "param_count.py"), str(dst)],
                         capture_output=True, text=True, check=True).stdout
    assert "counted: 80 " in out
