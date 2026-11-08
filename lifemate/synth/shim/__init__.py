"""zaic_tools for a synthetic split written by lifemate.synth.split (training data only, never a test split).

A synthetic split looks like an organiser split, but its catalog may rename apps, tools and parameters (a "world",
lifemate/synth/world.py) and its samples are augmented copies of base samples. Calls are translated back to the base
names and run by the base split's own zaic_tools package (lifemate_base.json says where it is), so tool results,
rejections and state hashes are the organisers' logic. The session records the calls as the agent made them, and
rejects a base name that the synthetic catalog renamed, as the real runtime would reject an unknown tool.

The base runtime can be extended (lifemate_base.json "extra_apps", "extra_catalogs") with app modules and catalog
entries from elsewhere: the public test apps (from the copy of their tool definitions and simulator code) or apps
invented for synthetic data.

Per-sample translation table, in state.json: _meta.aliases = {synthetic tool: [base tool, {synthetic param: base param}]}.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CONF = json.loads((_HERE / "lifemate_base.json").read_text(encoding="utf-8"))
_BASE_DIR = Path(_CONF["base_split_dir"])
_ALIAS = "zaic_tools_base_" + hashlib.sha1(str(_BASE_DIR).encode()).hexdigest()[:10]
if _ALIAS in sys.modules:
    base = sys.modules[_ALIAS]
else:
    _spec = importlib.util.spec_from_file_location(_ALIAS, _BASE_DIR / "zaic_tools" / "__init__.py",
                                                   submodule_search_locations=[str(_BASE_DIR / "zaic_tools")])
    base = importlib.util.module_from_spec(_spec)
    sys.modules[_ALIAS] = base
    _spec.loader.exec_module(base)


def _load_extra_apps(paths) -> None:
    """Load app modules written for another zaic_tools version (the public test apps) or for synthetic data (invented
    apps) as modules of the base apps package, so their relative imports (.base, ._shop_match, ..utils) resolve to
    the base runtime, and register their App classes in the base APPS and TOOLS."""
    apps_pkg = base.apps
    for path in sorted(paths, key=lambda p: (not Path(p).name.startswith("_"), Path(p).name)):  # helpers first
        path = Path(path)
        name = f"{apps_pkg.__name__}.{path.stem}"
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        for obj in vars(module).values():
            if isinstance(obj, type) and issubclass(obj, apps_pkg.App) and obj is not apps_pkg.App and obj.name:
                apps_pkg.APPS[obj.name] = obj
                for m in dir(obj):
                    fn = getattr(obj, m)
                    if not m.startswith("_") and callable(fn) and hasattr(fn, "kind"):
                        apps_pkg.TOOLS[f"{obj.name}.{m}"] = fn.kind


_load_extra_apps(_CONF.get("extra_apps") or [])
executor = base.executor
Session = base.Session
state_hash = base.state_hash
LIVE_APPS = base.LIVE_APPS
FREE_TEXT_KEYS = base.FREE_TEXT_KEYS
ASK = "sys.ask_missing_info"
_BASE_CATALOG = json.loads((_BASE_DIR / (_CONF.get("base_catalog") or f"{_CONF['base_split']}_tools_catalog.json"))
                           .read_text(encoding="utf-8"))
for _extra in _CONF.get("extra_catalogs") or []:  # [{"path": catalog file, "apps": [app ids]}]
    _apps = json.loads(Path(_extra["path"]).read_text(encoding="utf-8"))["apps"]
    _known = {a["id"] for a in _BASE_CATALOG["apps"]}
    _BASE_CATALOG["apps"] += [a for a in _apps if a["id"] in set(_extra["apps"]) and a["id"] not in _known]


class AliasSession:
    def __init__(self, session, aliases: dict, catalog_names: set):
        self.session = session
        self.aliases = {k: (v[0], dict(v[1])) for k, v in aliases.items()}
        self.catalog_names = catalog_names
        self.calls: list[dict] = []

    # -- translation --------------------------------------------------------------------------
    def _translate(self, name, arguments):
        args = dict(arguments or {}) if isinstance(arguments, dict) else {}
        if name == ASK:
            tool = args.get("tool_name")
            if isinstance(tool, str) and tool in self.aliases:
                base_tool, pmap = self.aliases[tool]
                args["tool_name"] = base_tool
                if isinstance(args.get("params"), list):
                    args["params"] = [pmap.get(p, p) if isinstance(p, str) else p for p in args["params"]]
            return name, args
        if name not in self.aliases:
            return None, args
        base_tool, pmap = self.aliases[name]
        return base_tool, {pmap.get(k, k): v for k, v in args.items()}

    def _untranslate_error(self, name, error):
        if not isinstance(error, str) or name not in self.aliases:
            return error
        base_tool, pmap = self.aliases[name]
        error = error.replace(base_tool, name)
        for new, old in pmap.items():
            if new != old:
                error = re.sub(rf"(?<![\w]){re.escape(old)}(?![\w])", new, error)
        return error

    def _unknown(self, name):
        if name in self.catalog_names:
            return f"tool '{name}' không thuộc app đã cài"
        return f"tool '{name}' không có trong catalog"

    # -- the ToolEnv API --------------------------------------------------------------------------
    def call(self, name, arguments=None):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments or {})})
        base_name, args = self._translate(name, arguments)
        if base_name is None:
            return {"ok": False, "error": self._unknown(name)}
        result = self.session.call(base_name, args)
        if isinstance(result, dict) and result.get("ok") is False and "error" in result:
            result = dict(result, error=self._untranslate_error(name, result["error"]))
        return result

    def validate(self, name, arguments=None):
        base_name, args = self._translate(name, arguments)
        if base_name is None:
            return {"ok": False, "error": self._unknown(name)}
        out = self.session.validate(base_name, args)
        if not out.get("ok"):
            out = dict(out, error=self._untranslate_error(name, out.get("error")))
        return out

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state(self):
        return self.session.get_state()

    def get_state_hash(self):
        return self.session.get_state_hash()


def ToolEnv(split: str, question_id: str, root=None):
    root = Path(root) if root else _HERE.parent.parent
    state = json.loads((root / split / f"{split}_environment" / question_id / "state.json").read_text(encoding="utf-8"))
    aliases = state["_meta"].get("aliases") or {}
    catalog = json.loads((root / split / f"{split}_tools_catalog.json").read_text(encoding="utf-8"))
    names = {t["name"] for a in catalog.get("apps", []) for t in a.get("tools", [])}
    entry = {k: v for k, v in state.items() if k != "_meta"}
    entry["_meta"] = {k: v for k, v in state["_meta"].items() if k != "aliases"}
    return AliasSession(base.Session(question_id, entry, _BASE_CATALOG), aliases, names)
