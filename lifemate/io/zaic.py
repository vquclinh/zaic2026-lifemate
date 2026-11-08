"""Loading the split's own zaic_tools package and opening one ToolEnv per sample.

Every split ships its own version of zaic_tools (hash rules, free-text keys and apps can differ), so the package is
always imported from the split folder, never from a copy. Each split's package is loaded under a unique module name,
which lets one process hold several splits (train and public_test during evaluation). Loading is serialised by a
lock: the threads of scripts/rollouts.py each build an Agent, and a synthetic split's package imports the base split's
package through sys.modules, so a second thread could otherwise see a half-initialised module.

`ToolEnv(split, id, root)` expects `<root>/<split>/...`. When the split folder is not named after the split (the
organisers mount it at /data), a temporary folder with a symlink named after the split is used as `root`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType

_LOADED: dict[str, "ZaicTools"] = {}
_LOCK = threading.RLock()


class ZaicTools:
    """The zaic_tools package of one split, plus the root folder that ToolEnv needs."""

    def __init__(self, module: ModuleType, split: str, split_dir: Path):
        self.module = module
        self.split = split
        self.split_dir = split_dir
        self.root = _env_root(split, split_dir)

    def tool_env(self, sample_id: str):
        """A fresh ToolEnv session for one sample. The runtime creates exactly one per sample."""
        return self.module.ToolEnv(self.split, sample_id, root=self.root)

    def simulator(self, sample: dict, catalog: dict | None):
        """A session built from an inline state (synthetic samples and RL rollouts; never used on test splits)."""
        return self.module.executor.Simulator(sample, catalog)

    def state_hash(self, state: dict) -> str:
        return self.module.state_hash(state)

    @property
    def live_apps(self) -> set[str]:
        return set(self.module.LIVE_APPS)

    @property
    def free_text_keys(self) -> set[str]:
        return set(self.module.FREE_TEXT_KEYS)


def _env_root(split: str, split_dir: Path) -> Path:
    if split_dir.name == split:
        return split_dir.parent
    tmp = Path(tempfile.mkdtemp(prefix="lifemate_root_"))
    (tmp / split).symlink_to(split_dir, target_is_directory=True)
    return tmp


def load_zaic_tools(split_dir: str | Path, split: str) -> ZaicTools:
    """Import `<split_dir>/zaic_tools` under a unique module name and cache it (thread-safe)."""
    split_dir = Path(split_dir).resolve()
    key = f"{split}:{split_dir}"
    with _LOCK:
        if key in _LOADED:
            return _LOADED[key]
        pkg_dir = split_dir / "zaic_tools"
        init = pkg_dir / "__init__.py"
        if not init.is_file():
            raise FileNotFoundError(f"zaic_tools not found in {split_dir}")
        alias = "zaic_tools_" + hashlib.sha1(key.encode()).hexdigest()[:10]
        spec = importlib.util.spec_from_file_location(alias, init, submodule_search_locations=[str(pkg_dir)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(alias, None)   # a failed import leaves no half-initialised module behind
            raise
        tools = ZaicTools(module, split, split_dir)
        _LOADED[key] = tools
        return tools
