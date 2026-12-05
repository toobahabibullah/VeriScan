"""Optimizer, scheduler and class-weight construction."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from ml.config import TrainConfig
from ml.data.manifest import ManifestRecord

SUPPORTED_OPTIMIZERS = {"adamw", "sgd"}


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW/SGD with no weight decay on biases and norm parameters.

    Decaying 1-D parameters (norms, biases) is a small but repeated source of
    accuracy loss, especially on small forensic datasets.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if not decay and not no_decay:
        raise RuntimeError("No trainable parameters: did you freeze the whole model?")

    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr)
    return torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9, nesterov=True)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> Any | None:
    """Linear warmup followed by cosine decay, stepped once per epoch."""
    if cfg.scheduler == "none":
        return None

    warmup = min(cfg.warmup_epochs, max(cfg.epochs - 1, 0))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs - warmup, 1), eta_min=cfg.lr * 0.01
    )
    if warmup <= 0:
        return cosine

    linear = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[linear, cosine], milestones=[warmup]
    )


def compute_class_weights(
    records: Sequence[ManifestRecord], class_names: Sequence[str]
) -> torch.Tensor | None:
    """Inverse-frequency weights for ``CrossEntropyLoss``.

    Returns ``None`` when ``train.class_weights`` is ``none``. A train split
    missing an entire class is an error: the model could never predict it.
    """
    index = {name: position for position, name in enumerate(class_names)}
    counts = np.zeros(len(class_names), dtype=np.float64)
    for record in records:
        counts[index[record.label]] += 1.0

    if np.any(counts == 0):
        missing = [class_names[i] for i in np.where(counts == 0)[0]]
        raise RuntimeError(
            f"Train split has no samples for class(es): {', '.join(missing)}. "
            "Rebuild the manifest or collect more data."
        )

    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)
