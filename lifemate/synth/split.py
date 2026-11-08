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


def runtime_conf(base_dir, base_split) -> dict:
    """lifemate_base.json for a split made from `base_dir`: the organisers' runtime of that split, or the runtime of
    the synthetic split it is made from."""
    base_dir = Path(base_dir).resolve()
    conf_path = base_dir / "zaic_tools" / "lifemate_base.json"
    if conf_path.is_file():
        return json.loads(conf_path.read_text(encoding="utf-8"))
    return {"base_split_dir": str(base_dir), "base_split": base_split}


def write_split(out_dir: str | Path, name: str, samples: list[dict], states: dict, catalog: dict,
                base_dir: str | Path, base_split: str, base_catalog: str | None = None,
                caches: list[dict] | None = None, extra: dict | None = None) -> Path:
    """`base_dir` is the labelled split the samples come from. When it is itself a synthetic split, the new split runs
    on that split's runtime (its lifemate_base.json is carried over). `extra`: {"apps": [module files],
    "catalogs": [{"path", "apps"}]} added to the runtime (lifemate/synth/shim)."""
    # written to a hidden folder and renamed at the end: an interrupted run never leaves a split that looks complete
    root = Path(out_dir) / name
    work = Path(out_dir) / f".{name}.partial"
    if work.exists():
        shutil.rmtree(work)
    env = work / f"{name}_environment"
    env.mkdir(parents=True)
    write_jsonl(work / f"{name}.jsonl", samples)
    (work / f"{name}_tools_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in samples:
        d = env / s["id"]
        d.mkdir()
        (d / "state.json").write_text(json.dumps(states[s["id"]], ensure_ascii=False), encoding="utf-8")
    base_dir = Path(base_dir).resolve()
    if (base_dir / "audio").exists():
        os.symlink(base_dir / "audio", work / "audio", target_is_directory=True)
    pkg = work / "zaic_tools"
    pkg.mkdir()
    shutil.copy(SHIM, pkg / "__init__.py")
    conf = runtime_conf(base_dir, base_split)
    if base_catalog:
        conf["base_catalog"] = base_catalog
    if extra:  # copied into the split, so it does not depend on where they were read from
        conf.setdefault("extra_apps", [])
        conf.setdefault("extra_catalogs", [])
        extra_dir = pkg / "extra"
        extra_dir.mkdir()
        final_extra = root.resolve() / "zaic_tools" / "extra"   # the paths the split has once renamed
        for path in extra.get("apps", []):
            shutil.copy(path, extra_dir / Path(path).name)
            conf["extra_apps"].append(str(final_extra / Path(path).name))
        for i, cat in enumerate(extra.get("catalogs", [])):
            shutil.copy(cat["path"], extra_dir / f"catalog_{i}.json")
            conf["extra_catalogs"].append({"path": str(final_extra / f"catalog_{i}.json"), "apps": list(cat["apps"])})
    (pkg / "lifemate_base.json").write_text(json.dumps(conf, indent=1))
    if caches:
        rows = []
        for s in samples:
            for cache in caches:
                row = cache.get(s.get("source_id", s["id"]))
                if row is not None:
                    rows.append(dict(row, id=s["id"]))
                    break
        write_jsonl(work / "transcripts.jsonl", rows)
    if root.exists():
        shutil.rmtree(root)
    work.rename(root)
    return root
