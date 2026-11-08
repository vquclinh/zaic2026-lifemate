"""load_zaic_tools from many threads at once (scripts/rollouts.py builds one Agent per worker thread): a synthetic
split's package imports its base package through sys.modules, so an unserialised load lets a thread see a
half-initialised base module."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from lifemate.io.zaic import load_zaic_tools

BASE = '''import time
time.sleep(0.2)   # a slow import widens the window a second thread could fall into
from . import apps
'''
WRAPPER = '''import hashlib, importlib.util, sys
from pathlib import Path
_BASE_DIR = Path({base!r})
_ALIAS = "zaic_tools_base_" + hashlib.sha1(str(_BASE_DIR).encode()).hexdigest()[:10]
if _ALIAS in sys.modules:
    base = sys.modules[_ALIAS]
else:
    _spec = importlib.util.spec_from_file_location(_ALIAS, _BASE_DIR / "zaic_tools" / "__init__.py",
                                                   submodule_search_locations=[str(_BASE_DIR / "zaic_tools")])
    base = importlib.util.module_from_spec(_spec)
    sys.modules[_ALIAS] = base
    _spec.loader.exec_module(base)
APPS = base.apps.APPS
'''


def test_threads_share_one_fully_loaded_package(tmp_path):
    base = tmp_path / "base"
    (base / "zaic_tools").mkdir(parents=True)
    (base / "zaic_tools" / "__init__.py").write_text(BASE)
    (base / "zaic_tools" / "apps.py").write_text("APPS = {'calendar': 1}\n")
    synth = tmp_path / "synthx"
    (synth / "zaic_tools").mkdir(parents=True)
    (synth / "zaic_tools" / "__init__.py").write_text(WRAPPER.format(base=str(base)))
    barrier = threading.Barrier(12)

    def load(_):
        barrier.wait()
        return load_zaic_tools(synth, "synthx").module

    with ThreadPoolExecutor(12) as pool:
        modules = list(pool.map(load, range(12)))
    assert len({id(m) for m in modules}) == 1
    assert modules[0].APPS == {"calendar": 1}
