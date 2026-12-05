"""Reproducibility helpers."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    ``cudnn.benchmark`` trades exact run-to-run determinism for speed. We keep
    it enabled because forensic datasets are order-shuffled anyway; if you need
    bitwise reproducibility, set it to ``False`` in the training script.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
