"""Writing a synthetic split in the organisers' layout, so every tool of the repo (agent, scorer, build_sft,
rollouts, run_eval) reads it like train:

    <out>/<name>/
        <name>.jsonl                      samples (with source_id and synth)
        <name>_tools_catalog.json         the world's catalog
        <name>_environment/<id>/state.json  base-named state, _meta.aliases for the shim
        audio -> <base split>/audio        the source samples' recordings (paths are unchanged)
        zaic_tools/                       lifemate/synth/shim + lifemate_base.json (where the base runtime is)
        transcripts.jsonl                 optional: the source samples' cached transcripts under the new ids
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ..io.dataset import write_jsonl

SHIM = Path(__file__).resolve().parent / "shim" / "__init__.py"


def write_split(out_dir: str | Path, name: str, samples: list[dict], states: dict, catalog: dict,
                base_dir: str | Path, base_split: str, base_catalog: str | None = None,
                caches: list[dict] | None = None) -> Path:
    root = Path(out_dir) / name
    if root.exists():
        shutil.rmtree(root)
    env = root / f"{name}_environment"
    env.mkdir(parents=True)
    write_jsonl(root / f"{name}.jsonl", samples)
    (root / f"{name}_tools_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in samples:
        d = env / s["id"]
        d.mkdir()
        (d / "state.json").write_text(json.dumps(states[s["id"]], ensure_ascii=False), encoding="utf-8")
    base_dir = Path(base_dir).resolve()
    if (base_dir / "audio").exists():
        os.symlink(base_dir / "audio", root / "audio", target_is_directory=True)
    pkg = root / "zaic_tools"
    pkg.mkdir()
    shutil.copy(SHIM, pkg / "__init__.py")
    conf = {"base_split_dir": str(base_dir), "base_split": base_split}
    if base_catalog:
        conf["base_catalog"] = base_catalog
    (pkg / "lifemate_base.json").write_text(json.dumps(conf, indent=1))
    if caches:
        rows = []
        for s in samples:
            for cache in caches:
                row = cache.get(s.get("source_id", s["id"]))
                if row is not None:
                    rows.append(dict(row, id=s["id"]))
                    break
        write_jsonl(root / "transcripts.jsonl", rows)
    return root
