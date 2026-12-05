"""Train/validation loops with AMP, gradient clipping and metric aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.eval.metrics import compute_metrics


@dataclass
class EvaluationOutput:
    loss: float
    metrics: dict[str, Any]
    y_true: list[int]
    y_pred: list[int]
    y_prob: np.ndarray
    paths: list[str]


def _set_batchnorm_eval(model: nn.Module) -> None:
    """Keep frozen backbone BN statistics fixed while the head trains."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    amp_enabled: bool,
    grad_clip_norm: float,
    num_classes: int,
    epoch: int,
    freeze_bn: bool = False,
    max_batches: int | None = None,
    show_progress: bool = True,
) -> dict[str, float]:
    model.train()
    if freeze_bn:
        _set_batchnorm_eval(model)

    running_loss = 0.0
    seen = 0
    predictions: list[int] = []
    targets: list[int] = []

    iterator: Iterable = loader
    if show_progress:
        total = len(loader) if max_batches is None else min(len(loader), max_batches)
        iterator = tqdm(loader, total=total, desc=f"train {epoch}", leave=False, dynamic_ncols=True)

    for step, batch in enumerate(iterator):
        if max_batches is not None and step >= max_batches:
            break

        images, labels = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip_norm and grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        seen += batch_size
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    if seen == 0:
        raise RuntimeError("Training loader produced no batches; check the manifest split")

    return {
        "loss": running_loss / seen,
        "accuracy": float(np.mean(np.asarray(predictions) == np.asarray(targets))),
        "macro_f1": float(
            f1_score(targets, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)
        ),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...],
    *,
    amp_enabled: bool,
    max_batches: int | None = None,
    show_progress: bool = True,
) -> EvaluationOutput:
    model.eval()
    running_loss = 0.0
    seen = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[np.ndarray] = []
    paths: list[str] = []

    iterator: Iterable = loader
    if show_progress:
        total = len(loader) if max_batches is None else min(len(loader), max_batches)
        iterator = tqdm(loader, total=total, desc="eval", leave=False, dynamic_ncols=True)

    for step, batch in enumerate(iterator):
        if max_batches is not None and step >= max_batches:
            break

        images = batch[0].to(device, non_blocking=True)
        labels = batch[1]
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels.to(device, non_blocking=True))

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        seen += batch_size

        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        if len(batch) >= 3:
            paths.extend(str(item) for item in batch[2])

    if seen == 0:
        raise RuntimeError("Evaluation loader produced no batches; check the split/manifest")

    y_prob = np.concatenate(probabilities, axis=0)
    metrics = compute_metrics(y_true, y_pred, y_prob, class_names)
    return EvaluationOutput(
        loss=running_loss / seen,
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        paths=paths,
    )
