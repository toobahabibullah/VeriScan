"""Training loops, optimizer utilities and the CLI entry point."""

from ml.train.engine import EvaluationOutput, evaluate_model, train_one_epoch
from ml.train.optim import build_optimizer, build_scheduler, compute_class_weights

__all__ = [
    "EvaluationOutput",
    "build_optimizer",
    "build_scheduler",
    "compute_class_weights",
    "evaluate_model",
    "train_one_epoch",
]
