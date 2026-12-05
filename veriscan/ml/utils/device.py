"""Device selection with explicit failures instead of silent CPU fallback."""

from __future__ import annotations

import torch


def resolve_device(preference: str = "auto") -> torch.device:
    """Return a torch device for ``auto``, ``cpu``, ``cuda`` or ``mps``.

    A requested-but-unavailable accelerator raises: training on CPU for an
    hour because CUDA was misspelled is worse than a clear error.
    """
    preference = preference.lower()
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "inference.device=cuda was requested but CUDA is unavailable. "
                "Install a CUDA build of PyTorch or use device=auto/cpu."
            )
        return torch.device("cuda")
    if preference == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("inference.device=mps was requested but MPS is unavailable.")
        return torch.device("mps")
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    raise ValueError(f"Unknown device preference: {preference!r}")
