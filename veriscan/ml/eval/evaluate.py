"""Evaluate a checkpoint on a split and write a small artifact bundle.

    python -m ml.eval.evaluate \
        --config ml/configs/experiments/efficientnet_b0.yaml --split test

Outputs (``reports/eval/<run>_<split>/``):
    metrics.json              accuracy, macro-F1, per-class scores, confusion matrix
    classification_report.txt scikit-learn report
    confusion_matrix.png
    misclassified.json        up to evaluation.save_misclassified errors
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch import nn

from ml.config import ConfigError, load_config
from ml.data.dataset import ManifestImageDataset, build_class_index, build_loader
from ml.data.manifest import load_manifest, records_for_split
from ml.data.transforms import build_eval_transform
from ml.eval.metrics import compute_metrics
from ml.models.factory import CheckpointError, load_checkpoint
from ml.train.engine import EvaluationOutput, evaluate_model
from ml.utils.device import resolve_device
from ml.utils.jsonio import write_json

LOGGER = logging.getLogger("veriscan.eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a VeriScan checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--checkpoint", help="Defaults to <checkpoints>/<run_name>/best.pt.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    try:
        cfg = load_config(args.config, overrides=args.set)
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from exc

    device = resolve_device(args.device or cfg.inference.device)
    paths = cfg.resolve_paths()
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else cfg.default_checkpoint()

    try:
        loaded = load_checkpoint(checkpoint_path, device)
    except CheckpointError as exc:
        raise SystemExit(str(exc)) from exc

    LOGGER.info(
        "Checkpoint: %s | model=%s | classes=%s | trained at %dpx",
        loaded.checkpoint_path,
        loaded.model_name,
        list(loaded.class_names),
        loaded.image_size,
    )

    records = load_manifest(paths.manifest, loaded.class_names)
    split_records = records_for_split(records, args.split)
    if not split_records:
        raise SystemExit(
            f"No '{args.split}' records in the manifest. If you only have train/val, "
            "evaluate with --split val (and do not report it as a test result)."
        )

    dataset = ManifestImageDataset(
        split_records,
        paths.data_root,
        build_eval_transform(loaded.image_size),
        build_class_index(loaded.class_names),
        include_path=True,
    )
    loader = build_loader(
        dataset,
        batch_size=cfg.evaluation.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
        shuffle=False,
        seed=cfg.seed,
    )

    output = evaluate_model(
        loaded.model,
        loader,
        nn.CrossEntropyLoss(),
        device,
        loaded.class_names,
        amp_enabled=cfg.train.amp and device.type == "cuda",
    )
    metrics_by_format = _metrics_by_format(output, loaded.class_names)

    output_dir = paths.reports / "eval" / f"{checkpoint_path.parent.name}_{args.split}"
    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(
        output_dir / "metrics.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(loaded.checkpoint_path),
            "model_name": loaded.model_name,
            "image_size": loaded.image_size,
            "split": args.split,
            "num_samples": len(split_records),
            "class_names": list(loaded.class_names),
            "loss": output.loss,
            "metrics": output.metrics,
            "metrics_by_format": metrics_by_format,
            "validation_metrics_at_training_best_epoch": loaded.metrics,
        },
    )

    report_sections = [
        "Overall",
        classification_report(
            output.y_true,
            output.y_pred,
            labels=list(range(len(loaded.class_names))),
            target_names=list(loaded.class_names),
            digits=4,
            zero_division=0,
        ),
    ]
    for image_format, format_metrics in metrics_by_format.items():
        indices = _indices_for_format(output.paths, image_format)
        report_sections.extend(
            [
                f"Format: {image_format} (n={format_metrics['num_samples']})",
                classification_report(
                    [output.y_true[index] for index in indices],
                    [output.y_pred[index] for index in indices],
                    labels=list(range(len(loaded.class_names))),
                    target_names=list(loaded.class_names),
                    digits=4,
                    zero_division=0,
                ),
            ]
        )
    (output_dir / "classification_report.txt").write_text(
        "\n\n".join(report_sections),
        encoding="utf-8",
    )

    _save_confusion_matrix(
        output.metrics["confusion_matrix"],
        loaded.class_names,
        output_dir / "confusion_matrix.png",
    )

    misclassified = []
    for index, (truth, prediction) in enumerate(zip(output.y_true, output.y_pred)):
        if truth == prediction:
            continue
        confidence = float(output.y_prob[index, prediction])
        misclassified.append(
            {
                "path": output.paths[index] if index < len(output.paths) else None,
                "true": loaded.class_names[truth],
                "predicted": loaded.class_names[prediction],
                "confidence": round(confidence, 4),
            }
        )
    misclassified.sort(key=lambda row: row["confidence"], reverse=True)
    write_json(
        output_dir / "misclassified.json",
        misclassified[: cfg.evaluation.save_misclassified],
    )

    LOGGER.info("Accuracy: %.4f | macro-F1: %.4f", output.metrics["accuracy"], output.metrics["macro_f1"])
    LOGGER.info("Top-2 accuracy: %.4f", output.metrics["top2_accuracy"])
    for image_format, format_metrics in metrics_by_format.items():
        LOGGER.info(
            "Format %s (n=%d) | accuracy: %.4f | macro-F1: %.4f",
            image_format,
            format_metrics["num_samples"],
            format_metrics["accuracy"],
            format_metrics["macro_f1"],
        )
    LOGGER.info(
        "Per-class recall: %s",
        {
            name: round(scores["recall"], 4)
            for name, scores in output.metrics["per_class"].items()
        },
    )
    LOGGER.info("Artifacts: %s", output_dir)
    LOGGER.info(
        "Interpretation: a high score on this split does not prove the model generalises "
        "to other generators, cameras or editing tools. Report the dataset and split."
    )


def _indices_for_format(paths: list[str], image_format: str) -> list[int]:
    return [
        index
        for index, path in enumerate(paths)
        if Path(path).suffix.lower().lstrip(".") == image_format
    ]


def _metrics_by_format(
    output: EvaluationOutput,
    class_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Compute metrics for each supported format from the overall predictions."""
    paths = output.paths
    if len(paths) != len(output.y_true):
        raise ValueError(
            "Evaluation output must include one image path per prediction "
            "to compute format-specific metrics."
        )

    indices_by_format: dict[str, list[int]] = defaultdict(list)
    for index, path in enumerate(paths):
        image_format = Path(path).suffix.lower().lstrip(".")
        if image_format in {"jpg", "tif", "bmp"}:
            indices_by_format[image_format].append(index)

    return {
        image_format: compute_metrics(
            [output.y_true[index] for index in indices],
            [output.y_pred[index] for index in indices],
            np.asarray(output.y_prob)[indices],
            class_names,
        )
        for image_format, indices in sorted(indices_by_format.items())
    }


def _save_confusion_matrix(
    matrix: list[list[int]], class_names: tuple[str, ...], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless: safe on Colab and servers
    import matplotlib.pyplot as plt
    import numpy as np

    array = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(array, cmap="Blues")
    axis.set_xticks(range(len(class_names)), labels=class_names, rotation=30, ha="right")
    axis.set_yticks(range(len(class_names)), labels=class_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Confusion matrix (counts)")

    threshold = array.max() / 2.0 if array.size else 0.0
    for row in range(array.shape[0]):
        for column in range(array.shape[1]):
            axis.text(
                column,
                row,
                str(int(array[row, column])),
                ha="center",
                va="center",
                color="white" if array[row, column] > threshold else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
