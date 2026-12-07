"""CPU-only feature-extraction training with a small ANN classifier head.

Run from ``veriscan/``:

    python -m ml.train.train_light --config ml/configs/experiments/cifake_light.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from ml.config import Config, PROJECT_ROOT, ConfigError, load_config, save_config, to_dict
from ml.data.dataset import ManifestImageDataset, build_class_index, build_loader
from ml.data.manifest import (
    ManifestRecord,
    count_missing_files,
    find_group_leaks,
    load_manifest,
    records_for_split,
)
from ml.data.transforms import ImageSeededFeatureTransform
from ml.models.factory import build_model_from_config, save_checkpoint
from ml.utils.jsonio import write_json
from ml.utils.seed import set_seed

LOGGER = logging.getLogger("veriscan.train_light")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an EfficientNet-B0 feature head on CPU."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Config override, e.g. --set data.max_per_class=200.",
    )
    return parser.parse_args()


def limit_records_per_class(
    records: Sequence[ManifestRecord],
    class_names: Sequence[str],
    max_per_class: int,
    seed: int,
) -> list[ManifestRecord]:
    """Cap each class across the full dataset without moving or splitting groups."""
    if max_per_class < 0:
        raise ValueError("max_per_class must be >= 0")
    if max_per_class == 0:
        return list(records)

    totals = Counter(record.label for record in records)
    if all(totals[name] <= max_per_class for name in class_names):
        return list(records)

    quotas: dict[str, dict[str, int]] = {}
    for label in class_names:
        total = totals[label]
        target = min(total, max_per_class)
        split_counts = {
            split: sum(
                record.label == label and record.split == split for record in records
            )
            for split in SPLITS
        }
        split_quotas = {
            split: math.floor(target * count / total) if total else 0
            for split, count in split_counts.items()
        }
        remaining = target - sum(split_quotas.values())
        ranked_splits = sorted(
            SPLITS,
            key=lambda split: (
                target * split_counts[split] / total - split_quotas[split]
                if total
                else 0,
                split_counts[split] - split_quotas[split],
            ),
            reverse=True,
        )
        for split in ranked_splits:
            if remaining == 0:
                break
            if split_quotas[split] < split_counts[split]:
                split_quotas[split] += 1
                remaining -= 1
        quotas[label] = split_quotas

    grouped: dict[str, dict[str, list[ManifestRecord]]] = {
        split: defaultdict(list) for split in SPLITS
    }
    for record in records:
        grouped[record.split][record.group_id].append(record)

    selected_groups: set[tuple[str, str]] = set()
    for split_index, split in enumerate(SPLITS):
        current = Counter()
        candidates = sorted(grouped[split])
        random.Random(seed + split_index).shuffle(candidates)
        for group_id in candidates:
            additions = Counter(
                record.label for record in grouped[split][group_id]
            )
            if all(
                current[label] + additions[label] <= quotas[label][split]
                for label in class_names
            ):
                selected_groups.add((split, group_id))
                current.update(additions)

    selected = [
        record
        for record in records
        if (record.split, record.group_id) in selected_groups
    ]
    return selected


def _cache_fingerprint(
    records: Sequence[ManifestRecord],
    data_root: Path,
    cfg: Config,
    model: nn.Module,
) -> str:
    file_facts = []
    for record in records:
        stat = (data_root / record.path).stat()
        file_facts.append(
            (
                record.path,
                record.label,
                record.split,
                record.group_id,
                stat.st_size,
                stat.st_mtime_ns,
            )
        )
    pretrained_cfg = getattr(model, "pretrained_cfg", {})
    weights_ref = (
        pretrained_cfg.get("url") or pretrained_cfg.get("hf_hub_id")
        if isinstance(pretrained_cfg, dict)
        else str(pretrained_cfg)
    )
    identity = {
        "version": 1,
        "run_name": cfg.train.run_name,
        "model": cfg.model.name,
        "timm_version": str(timm.__version__),
        "weights_ref": weights_ref,
        "image_size": cfg.data.image_size,
        "jpeg_recompression": cfg.data.jpeg_recompression,
        "seed": cfg.seed,
        "class_names": list(cfg.data.class_names),
        "files": file_facts,
    }
    if cfg.data.jpeg_recompression:
        identity["version"] = 2
        identity["feature_transform"] = "per-image-sha256-seeded"
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _extract_features(
    model: nn.Module,
    records: Sequence[ManifestRecord],
    data_root: Path,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    class_to_idx = build_class_index(cfg.data.class_names)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    splits: list[str] = []
    transform = ImageSeededFeatureTransform(cfg.data)

    for split in SPLITS:
        split_records = records_for_split(records, split)
        if not split_records:
            continue
        dataset = ManifestImageDataset(
            split_records,
            data_root,
            transform,
            class_to_idx,
        )
        loader = build_loader(
            dataset,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.data.num_workers,
            pin_memory=False,
            shuffle=False,
            seed=cfg.seed,
        )
        for images, batch_labels in tqdm(
            loader, desc=f"Extract {split}", unit="batch"
        ):
            with torch.inference_mode():
                pooled = model.forward_head(
                    model.forward_features(images), pre_logits=True
                )
            features.append(pooled.cpu().numpy().astype(np.float32, copy=False))
            labels.append(batch_labels.numpy().astype(np.int64, copy=False))
            splits.extend([split] * len(batch_labels))

    return (
        np.concatenate(features, axis=0),
        np.concatenate(labels, axis=0),
        np.asarray(splits, dtype=str),
    )


def _load_or_extract_features(
    cache_path: Path,
    records: Sequence[ManifestRecord],
    data_root: Path,
    cfg: Config,
    model: nn.Module,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fingerprint = _cache_fingerprint(records, data_root, cfg, model)
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                cached_fingerprint = str(cache["fingerprint"].item())
                features = cache["features"]
                labels = cache["labels"]
                splits = cache["splits"]
            cache_shapes_match = (
                features.ndim == 2
                and len(features) == len(records)
                and labels.shape == (len(records),)
                and splits.shape == (len(records),)
            )
            if cached_fingerprint == fingerprint and cache_shapes_match:
                LOGGER.info("Using cached features: %s", cache_path)
                return features, labels, splits
            LOGGER.info("Feature cache is stale; extracting features again.")
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            LOGGER.warning("Could not use feature cache %s: %s", cache_path, exc)

    features, labels, splits = _extract_features(model, records, data_root, cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(".npz.tmp")
    try:
        with temporary_path.open("wb") as stream:
            np.savez_compressed(
                stream,
                fingerprint=np.asarray(fingerprint),
                features=features,
                labels=labels,
                splits=splits,
            )
        os.replace(temporary_path, cache_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    LOGGER.info("Cached %d feature vectors: %s", len(features), cache_path)
    return features, labels, splits


def _split_counts(
    records: Sequence[ManifestRecord], class_names: Sequence[str]
) -> dict[str, dict[str, int]]:
    return {
        split: {
            label: sum(
                record.split == split and record.label == label for record in records
            )
            for label in class_names
        }
        for split in SPLITS
    }


def _evaluate_head(
    head: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
) -> tuple[float, float, np.ndarray]:
    head.eval()
    with torch.inference_mode():
        logits = head(features)
        loss = float(criterion(logits, labels).item())
        predictions = logits.argmax(dim=1)
        probabilities = logits.softmax(dim=1)
    accuracy = float((predictions == labels).float().mean().item())
    return loss, accuracy, probabilities.cpu().numpy()


def _plot_training_curves(history: Sequence[dict[str, float]], destination: Path) -> None:
    epochs = [int(entry["epoch"]) for entry in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], label="train")
    axes[0].plot(epochs, [entry["val_loss"] for entry in history], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[1].plot(epochs, [entry["train_accuracy"] for entry in history], label="train")
    axes[1].plot(epochs, [entry["val_accuracy"] for entry in history], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def _plot_test_results(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    output_dir: Path,
) -> None:
    y_pred = y_prob.argmax(axis=1)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Test confusion matrix",
    )
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_prob[:, 1])
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(false_positive_rate, true_positive_rate, label="test ROC")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Test ROC curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close(figure)


def _test_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    y_pred = y_prob.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob[:, 1])),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def run_training(cfg: Config) -> dict[str, Any]:
    if cfg.model.name != "efficientnet_b0":
        raise ValueError("train_light supports only the timm efficientnet_b0 backbone")
    if not cfg.model.pretrained:
        raise ValueError("train_light requires model.pretrained=true")
    if not cfg.model.freeze_backbone:
        raise ValueError("train_light requires model.freeze_backbone=true")
    if cfg.model.head_type != "mlp":
        raise ValueError("train_light requires model.head_type=mlp")
    if len(cfg.data.class_names) != 2:
        raise ValueError("train_light requires exactly two class names")
    if Path(cfg.train.run_name).name != cfg.train.run_name:
        raise ValueError("train.run_name must be a single directory/file name")

    run_started = time.perf_counter()
    set_seed(cfg.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    paths = cfg.resolve_paths()
    records = load_manifest(paths.manifest, cfg.data.class_names)

    leaks = find_group_leaks(records)
    if leaks:
        raise ValueError(
            f"The manifest has {len(leaks)} group(s) spanning multiple splits; "
            "fix the manifest before training."
        )
    selected_records = limit_records_per_class(
        records, cfg.data.class_names, cfg.data.max_per_class, cfg.seed
    )
    missing = count_missing_files(selected_records, paths.data_root)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} selected manifest image(s) are missing under "
            f"{paths.data_root}, e.g. {missing[:3]}"
        )

    counts = _split_counts(selected_records, cfg.data.class_names)
    for split in SPLITS:
        if any(counts[split][label] == 0 for label in cfg.data.class_names):
            raise ValueError(
                f"Selected data must contain every class in the {split!r} split; "
                f"counts are {counts[split]}. Increase data.max_per_class."
            )
    LOGGER.info("Selected samples by split/class: %s", counts)

    model = build_model_from_config(cfg).cpu()
    model.eval()
    cache_path = PROJECT_ROOT / "ml" / "data" / "features" / f"{cfg.train.run_name}.npz"
    started = time.perf_counter()
    features, labels, splits = _load_or_extract_features(
        cache_path, selected_records, paths.data_root, cfg, model
    )
    feature_seconds = time.perf_counter() - started

    split_masks = {split: splits == split for split in SPLITS}
    feature_tensor = torch.from_numpy(features)
    label_tensor = torch.from_numpy(labels).long()
    train_features = feature_tensor[split_masks["train"]]
    train_labels = label_tensor[split_masks["train"]]
    val_features = feature_tensor[split_masks["val"]]
    val_labels = label_tensor[split_masks["val"]]
    test_features = feature_tensor[split_masks["test"]]
    test_labels = label_tensor[split_masks["test"]]

    class_counts = torch.bincount(train_labels, minlength=2).float()
    if torch.any(class_counts == 0):
        raise ValueError("The selected train split must contain both classes.")
    class_weights = class_counts.sum() / (2.0 * class_counts)
    train_criterion = nn.CrossEntropyLoss(weight=class_weights)
    eval_criterion = nn.CrossEntropyLoss()
    head = model.get_classifier().cpu()
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=cfg.train.batch_size,
        shuffle=True,
        generator=generator,
    )

    output_dir = paths.reports / cfg.train.run_name
    checkpoint_dir = paths.checkpoints / cfg.train.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, checkpoint_dir / "config_used.yaml")

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_head_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    training_started = time.perf_counter()

    for epoch in range(1, cfg.train.epochs + 1):
        head.train()
        loss_total = 0.0
        correct = 0
        sample_total = 0
        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_features)
            loss = train_criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            batch_size = len(batch_labels)
            loss_total += float(loss.item()) * batch_size
            correct += int((logits.argmax(dim=1) == batch_labels).sum().item())
            sample_total += batch_size

        train_loss = loss_total / sample_total
        train_accuracy = correct / sample_total
        val_loss, val_accuracy, _ = _evaluate_head(
            head, val_features, val_labels, eval_criterion
        )
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_head_state = {
                name: tensor.detach().clone()
                for name, tensor in head.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        entry = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(entry)
        LOGGER.info(
            "epoch %02d/%02d | train loss %.4f acc %.4f | val loss %.4f acc %.4f%s",
            epoch,
            cfg.train.epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            " *" if improved else "",
        )

        if (
            cfg.train.early_stopping_patience > 0
            and epochs_without_improvement >= cfg.train.early_stopping_patience
        ):
            LOGGER.info(
                "Early stopping after %d epochs without validation-loss improvement.",
                epochs_without_improvement,
            )
            break

    if best_head_state is None:
        raise RuntimeError("Training completed without selecting a best classifier head.")
    head.load_state_dict(best_head_state)
    test_loss, test_accuracy, test_probabilities = _evaluate_head(
        head, test_features, test_labels, eval_criterion
    )
    y_true = test_labels.numpy()
    metrics = _test_metrics(y_true, test_probabilities)
    metrics["loss"] = test_loss
    metrics["accuracy"] = test_accuracy

    model.classifier.load_state_dict(best_head_state)
    checkpoint_path = save_checkpoint(
        checkpoint_dir / "best.pt",
        model,
        cfg,
        epoch=best_epoch,
        metrics={
            "val_loss": best_val_loss,
            "best_epoch": best_epoch,
        },
    )
    _plot_training_curves(history, output_dir / "training_curves.png")
    _plot_test_results(y_true, test_probabilities, cfg.data.class_names, output_dir)
    write_json(output_dir / "history.json", history)
    result = {
        "run_name": cfg.train.run_name,
        "model_name": cfg.model.name,
        "class_names": list(cfg.data.class_names),
        "image_size": cfg.data.image_size,
        "max_per_class": cfg.data.max_per_class or None,
        "samples_by_split": counts,
        "cache": str(cache_path),
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "test": metrics,
        "training_seconds": round(time.perf_counter() - training_started, 2),
        "feature_seconds": round(feature_seconds, 2),
        "total_seconds": round(time.perf_counter() - run_started, 2),
        "config": to_dict(cfg),
    }
    write_json(output_dir / "metrics.json", result)
    LOGGER.info("Test metrics: %s", metrics)
    LOGGER.info("Checkpoint: %s", checkpoint_path)
    LOGGER.info("Reports: %s", output_dir)
    LOGGER.info(
        "Timing: feature preparation %.1fs; training/evaluation %.1fs; total %.1fs",
        feature_seconds,
        result["training_seconds"],
        result["total_seconds"],
    )
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    try:
        cfg = load_config(args.config, overrides=args.set)
        run_training(cfg)
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from exc


if __name__ == "__main__":
    main()
