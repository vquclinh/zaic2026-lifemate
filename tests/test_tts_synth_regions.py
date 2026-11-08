"""scripts/tts_synth.py: the region of each preset voice (v3 Turbo drops it from tts._preset_voices)."""
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import tts_synth


def _fake(monkeypatch, tmp_path, asset: dict | None):
    pkg = tmp_path / "vieneu"
    (pkg / "assets").mkdir(parents=True)
    if asset is not None:
        (pkg / "assets" / "voices_v3_turbo.json").write_text(json.dumps({"presets": asset}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(__file__=str(pkg / "__init__.py")))


PRESETS = {"A": {"description": "Nam · Bắc · Tự nhiên"}, "B": {"description": "Nữ · Nam · Tin tức"},
           "C": {"description": "Nam · Trung · Kể chuyện"}}


def test_regions_from_the_package_voice_file(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {"A": {"region": "Bắc"}, "B": {"region": "Nam"}, "C": {"region": "Trung"}})
    tts = types.SimpleNamespace(_preset_voices={n: {"description": ""} for n in PRESETS})
    assert tts_synth.voice_regions(tts) == {"A": "north", "B": "south", "C": "central"}


def test_regions_from_the_description_second_field(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, None)
    tts = types.SimpleNamespace(_preset_voices=PRESETS)
    assert tts_synth.voice_regions(tts) == {"A": "north", "B": "south", "C": "central"}
