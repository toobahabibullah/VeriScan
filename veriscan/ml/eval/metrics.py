"""Classification metrics shared by training and evaluation.

Macro-F1 is the default selection metric because the three classes are usually
imbalanced: a model that never predicts ``manipulated`` can still score high
accuracy. Always report per-class recall alongside the headline number.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: np.ndarray | None,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Return accuracy, macro/balanced metrics, per-class scores and confusion matrix."""
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    labels = np.arange(num_classes)

    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        true, pred, labels=labels, zero_division=0
    )

    metrics: dict[str, Any] = {
        "num_samples": int(true.size),
        "accuracy": float(accuracy_score(true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred)),
        "macro_precision": float(
            precision_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(true, pred, labels=labels, average="macro", zero_division=0)
        ),
        "per_class": {
            name: {
                "precision": float(per_precision[index]),
                "recall": float(per_recall[index]),
                "f1": float(per_f1[index]),
                "support": int(per_support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
    }

    if y_prob is not None and num_classes >= 2 and len(y_prob) == len(true):
        probabilities = np.asarray(y_prob, dtype=np.float64)
        k = min(2, num_classes)
        top_k = np.argsort(probabilities, axis=1)[:, -k:]
        metrics["top2_accuracy"] = float(
            np.any(top_k == true[:, None], axis=1).mean()
        )
    else:
        metrics["top2_accuracy"] = float("nan")

    return metrics
