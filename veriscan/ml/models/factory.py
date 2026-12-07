"""timm model factory and checkpoint I/O.

The checkpoint stores everything inference needs (backbone name, class order,
training resolution, validation metrics) so the API never has to guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

from ml.config import Config, to_dict


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, corrupt or incompatible."""


@dataclass(frozen=True)
class LoadedModel:
    model: nn.Module
    class_names: tuple[str, ...]
    model_name: str
    image_size: int
    checkpoint_path: Path
    metrics: dict[str, Any]
    epoch: int


class FlatMLP(nn.Module):
    """Small fully-connected baseline for low-resolution RGB images."""

    def __init__(self, image_size: int, num_classes: int, drop_rate: float) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, 512),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(inputs)


def build_model(
    name: str,
    num_classes: int,
    *,
    pretrained: bool = True,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
    image_size: int = 224,
    head_type: str = "linear",
    head_hidden_dim: int = 256,
) -> nn.Module:
    """Create an MLP or timm backbone with a fresh classifier head."""
    if name.lower() == "mlp":
        return FlatMLP(image_size, num_classes, drop_rate)

    try:
        model = timm.create_model(
            name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
        )
    except (RuntimeError, ValueError) as exc:
        raise CheckpointError(
            f"Could not create timm model {name!r}. Check the name against "
            f"`timm.list_models()` and the pretrained weights download."
        ) from exc
    if head_type == "mlp":
        classifier = model.get_classifier()
        input_dim = getattr(classifier, "in_features", None)
        if not isinstance(input_dim, int) or not hasattr(model, "classifier"):
            raise CheckpointError(
                f"Model {name!r} cannot use the configured MLP classifier head."
            )
        model.classifier = nn.Sequential(
            nn.Linear(input_dim, head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(head_hidden_dim, num_classes),
        )
    elif head_type != "linear":
        raise CheckpointError(f"Unsupported classifier head type: {head_type!r}")
    return model


def build_model_from_config(cfg: Config) -> nn.Module:
    model = build_model(
        cfg.model.name,
        cfg.data.num_classes,
        pretrained=cfg.model.pretrained,
        drop_rate=cfg.model.drop_rate,
        drop_path_rate=cfg.model.drop_path_rate,
        image_size=cfg.data.image_size,
        head_type=cfg.model.head_type,
        head_hidden_dim=cfg.model.head_hidden_dim,
    )
    if cfg.model.freeze_backbone:
        freeze_backbone(model)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Train only the classifier head (linear-probe style baseline)."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    classifier = model.get_classifier()
    for parameter in classifier.parameters():
        parameter.requires_grad = True


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg: Config,
    *,
    epoch: int,
    metrics: dict[str, Any],
) -> Path:
    """Persist weights + metadata needed for standalone inference."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Move to CPU so the checkpoint loads on machines without the training GPU.
    cpu_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}

    payload = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": cfg.model.name,
        "num_classes": cfg.data.num_classes,
        "class_names": list(cfg.data.class_names),
        "image_size": cfg.data.image_size,
        "drop_rate": cfg.model.drop_rate,
        "drop_path_rate": cfg.model.drop_path_rate,
        "head_type": cfg.model.head_type,
        "head_hidden_dim": cfg.model.head_hidden_dim,
        "epoch": int(epoch),
        "metrics": metrics,
        "config": to_dict(cfg),
        "state_dict": cpu_state,
        # Plain str: TorchVersion objects are not allowlisted by weights_only=True.
        "timm_version": str(timm.__version__),
        "torch_version": str(torch.__version__),
    }
    torch.save(payload, destination)
    return destination


def load_checkpoint(path: str | Path, device: torch.device) -> LoadedModel:
    """Rebuild a model from a VeriScan checkpoint and set it to eval mode."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise CheckpointError(
            f"Checkpoint not found: {checkpoint_path}. Train one first with "
            "`python -m ml.train.train --config ...`, or point inference.checkpoint "
            "at an existing run."
        )

    try:
        # weights_only=True blocks arbitrary pickle payloads. Our checkpoint only
        # contains tensors and plain Python containers, so it stays loadable.
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises several types for corrupt archives
        raise CheckpointError(f"Could not read checkpoint {checkpoint_path}: {exc}") from exc

    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise CheckpointError(f"{checkpoint_path} is not a VeriScan checkpoint")

    class_names = tuple(payload.get("class_names") or ())
    model_name = payload.get("model_name")
    num_classes = payload.get("num_classes")
    if not class_names or not model_name:
        raise CheckpointError(
            f"{checkpoint_path} is missing model_name/class_names; retrain with this version."
        )
    if num_classes != len(class_names):
        raise CheckpointError(
            f"{checkpoint_path}: num_classes={num_classes} but "
            f"{len(class_names)} class names were stored."
        )

    model = build_model(
        str(model_name),
        int(num_classes),
        pretrained=False,  # weights come from the checkpoint
        drop_rate=float(payload.get("drop_rate", 0.0)),
        drop_path_rate=float(payload.get("drop_path_rate", 0.0)),
        image_size=int(payload.get("image_size", 224)),
        head_type=str(payload.get("head_type", "linear")),
        head_hidden_dim=int(payload.get("head_hidden_dim", 256)),
    )
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError(
            f"{checkpoint_path} does not match model {model_name!r}: {exc}"
        ) from exc

    model.to(device)
    model.eval()
    return LoadedModel(
        model=model,
        class_names=class_names,
        model_name=str(model_name),
        image_size=int(payload.get("image_size", 224)),
        checkpoint_path=checkpoint_path.resolve(),
        metrics=dict(payload.get("metrics") or {}),
        epoch=int(payload.get("epoch", 0)),
    )
