"""Training entry point.

Run from ``veriscan/``:

    python -m ml.train.train --config ml/configs/experiments/efficientnet_b0.yaml

Colab/Kaggle override (no file edits):

    python -m ml.train.train --config ml/configs/experiments/efficientnet_b0.yaml \
        --set paths.data_root=/content/drive/MyDrive/veriscan_data \
        --set paths.manifest=/content/drive/MyDrive/veriscan_data/manifest.csv \
        --set train.epochs=15
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ml.config import ConfigError, load_config, save_config, to_dict
from ml.data.dataset import ManifestImageDataset, build_class_index, build_loader
from ml.data.manifest import (
    count_missing_files,
    find_group_leaks,
    load_manifest,
    records_for_split,
)
from ml.data.transforms import build_eval_transform, build_train_transform
from ml.models.factory import build_model_from_config, save_checkpoint
from ml.train.engine import evaluate_model, train_one_epoch
from ml.train.optim import build_optimizer, build_scheduler, compute_class_weights
from ml.utils.device import resolve_device
from ml.utils.jsonio import write_json
from ml.utils.seed import set_seed

LOGGER = logging.getLogger("veriscan.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a VeriScan classifier.")
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Config override, e.g. --set train.epochs=3 (repeatable).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="auto | cpu | cuda | mps (defaults to inference.device from config).",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Debug/smoke only: cap train and val batches per epoch.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    try:
        cfg = load_config(args.config, overrides=args.set)
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from exc

    set_seed(cfg.seed)
    device = resolve_device(args.device or cfg.inference.device)
    paths = cfg.resolve_paths()

    LOGGER.info("Config: %s", Path(args.config).resolve())
    LOGGER.info("Run: %s | backbone=%s | device=%s", cfg.train.run_name, cfg.model.name, device)

    # ------------------------------------------------------------------ data
    records = load_manifest(paths.manifest, cfg.data.class_names)
    train_records = records_for_split(records, "train")
    val_records = records_for_split(records, "val")
    if not train_records:
        raise SystemExit("The manifest has no 'train' rows. Rebuild it with ml.data.build_manifest.")
    if not val_records:
        raise SystemExit("The manifest has no 'val' rows; early stopping/selection needs validation data.")

    missing = count_missing_files(records, paths.data_root)
    if missing:
        raise SystemExit(
            f"{len(missing)} manifest image(s) are missing under {paths.data_root}, "
            f"e.g. {missing[:3]}. Fix paths before training."
        )

    leaks = find_group_leaks(records)
    if leaks:
        LOGGER.warning(
            "Group leakage in %d group(s). Validation metrics will be optimistic; "
            "fix group_id values in the manifest.",
            len(leaks),
        )

    class_to_idx = build_class_index(cfg.data.class_names)
    train_dataset = ManifestImageDataset(
        train_records,
        paths.data_root,
        build_train_transform(cfg.data),
        class_to_idx,
    )
    val_dataset = ManifestImageDataset(
        val_records,
        paths.data_root,
        build_eval_transform(cfg.data.image_size),
        class_to_idx,
        include_path=True,
    )

    train_loader = build_loader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        shuffle=True,
        seed=cfg.seed,
        drop_last=len(train_records) >= cfg.train.batch_size,
    )
    val_loader = build_loader(
        val_dataset,
        batch_size=cfg.evaluation.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        shuffle=False,
        seed=cfg.seed,
    )

    LOGGER.info(
        "Samples: train=%d val=%d | classes=%s",
        len(train_records),
        len(val_records),
        list(cfg.data.class_names),
    )

    # ----------------------------------------------------------------- model
    model = build_model_from_config(cfg).to(device)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    LOGGER.info(
        "Parameters: %.1fM total, %.1fM trainable",
        total_parameters / 1e6,
        trainable_parameters / 1e6,
    )

    class_weights = None
    if cfg.train.class_weights == "balanced":
        class_weights = compute_class_weights(train_records, cfg.data.class_names).to(device)
        LOGGER.info("Class weights: %s", [round(float(w), 3) for w in class_weights.cpu()])

    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=cfg.train.label_smoothing
    )
    optimizer = build_optimizer(model, cfg.train)
    scheduler = build_scheduler(optimizer, cfg.train)

    amp_enabled = cfg.train.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    LOGGER.info("Mixed precision: %s", "on (fp16)" if amp_enabled else "off")

    # ------------------------------------------------------------ checkpoints
    run_dir = paths.checkpoints / cfg.train.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config_used.yaml")
    history_path = run_dir / "history.json"

    best_epoch = 0
    best_value = float("-inf") if cfg.train.monitor == "macro_f1" else float("inf")
    best_metrics: dict[str, Any] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- train
    for epoch in range(1, cfg.train.epochs + 1):
        started = time.perf_counter()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            amp_enabled=amp_enabled,
            grad_clip_norm=cfg.train.grad_clip_norm,
            num_classes=cfg.data.num_classes,
            epoch=epoch,
            freeze_bn=cfg.model.freeze_backbone,
            max_batches=args.max_batches,
        )
        val_output = evaluate_model(
            model,
            val_loader,
            nn.CrossEntropyLoss(),
            device,
            cfg.data.class_names,
            amp_enabled=amp_enabled,
            max_batches=args.max_batches,
        )
        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - started
        learning_rate = float(optimizer.param_groups[0]["lr"])
        current_value = (
            val_output.metrics["macro_f1"]
            if cfg.train.monitor == "macro_f1"
            else val_output.loss
        )
        improved = current_value > best_value if cfg.train.monitor == "macro_f1" else current_value < best_value

        if improved:
            best_value = current_value
            best_epoch = epoch
            best_metrics = dict(val_output.metrics)
            epochs_without_improvement = 0
            save_checkpoint(
                run_dir / "best.pt", model, cfg, epoch=epoch, metrics=val_output.metrics
            )
        else:
            epochs_without_improvement += 1

        save_checkpoint(
            run_dir / "last.pt", model, cfg, epoch=epoch, metrics=val_output.metrics
        )

        entry = {
            "epoch": epoch,
            "lr": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_output.loss,
            "val_accuracy": val_output.metrics["accuracy"],
            "val_macro_f1": val_output.metrics["macro_f1"],
            "seconds": round(elapsed, 2),
            "improved": improved,
        }
        history.append(entry)
        write_json(
            history_path,
            {
                "run_name": cfg.train.run_name,
                "monitor": cfg.train.monitor,
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "config": to_dict(cfg),
                "epochs": history,
            },
        )

        LOGGER.info(
            "epoch %02d/%02d | lr %.2e | train loss %.4f acc %.4f f1 %.4f | "
            "val loss %.4f acc %.4f f1 %.4f | %5.1fs%s",
            epoch,
            cfg.train.epochs,
            learning_rate,
            train_metrics["loss"],
            train_metrics["accuracy"],
            train_metrics["macro_f1"],
            val_output.loss,
            val_output.metrics["accuracy"],
            val_output.metrics["macro_f1"],
            elapsed,
            " *" if improved else "",
        )

        if (
            cfg.train.early_stopping_patience > 0
            and epochs_without_improvement >= cfg.train.early_stopping_patience
        ):
            LOGGER.info(
                "Early stopping: %d epochs without %s improvement.",
                epochs_without_improvement,
                cfg.train.monitor,
            )
            break

    LOGGER.info("Best epoch: %d", best_epoch)
    if best_metrics:
        LOGGER.info(
            "Best val macro-F1: %.4f | per-class recall: %s",
            best_metrics["macro_f1"],
            {name: round(scores["recall"], 3) for name, scores in best_metrics["per_class"].items()},
        )
    LOGGER.info("Checkpoint: %s", run_dir / "best.pt")
    LOGGER.info(
        "Reminder: these numbers describe this dataset split only. Validate on unseen "
        "sources before presenting the model as a general forensic detector."
    )


if __name__ == "__main__":
    main()
