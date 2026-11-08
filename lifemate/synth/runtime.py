"""Extending an organisers' zaic_tools package with app modules from elsewhere (the public test apps, invented
apps). The same code runs inside every synthetic split's zaic_tools shim (lifemate/synth/shim)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def extend_runtime(module, paths) -> list[str]:
    """Load each app module file as a module of `module.apps`, so its relative imports (.base, ._shop_match, ..utils)
    resolve to that runtime, and register its App classes in APPS and TOOLS. Returns the app names added."""
    apps_pkg = module.apps
    added = []
    for path in sorted(paths, key=lambda p: (not Path(p).name.startswith("_"), Path(p).name)):  # helpers first
        path = Path(path)
        name = f"{apps_pkg.__name__}.{path.stem}"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        for obj in vars(sys.modules[name]).values():
            if isinstance(obj, type) and issubclass(obj, apps_pkg.App) and obj is not apps_pkg.App and obj.name:
                apps_pkg.APPS[obj.name] = obj
                added.append(obj.name)
                for m in dir(obj):
                    fn = getattr(obj, m)
                    if not m.startswith("_") and callable(fn) and hasattr(fn, "kind"):
                        apps_pkg.TOOLS[f"{obj.name}.{m}"] = fn.kind
    return added
