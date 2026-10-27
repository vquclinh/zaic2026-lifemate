"""Reproducibility settings, applied before any model is loaded."""
from __future__ import annotations

import os
import random


def set_determinism(seed: int, batch_invariant: bool = False) -> None:
    # vLLM batch invariance (identical outputs whatever the batch composition) needs compute capability >= 8.0 and is
    # not documented for hybrid linear-attention models such as Qwen3.5, so it is opt-in and checked on Colab first.
    if batch_invariant:
        os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
