"""Model loading + single-image inference with Grad-CAM.

The service is process-wide and lazy: the first prediction (or API startup)
loads the checkpoint. A lock serialises forward passes because Grad-CAM keeps
per-call state on the model hook.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.services.limitations import DISCLAIMER, LIMITATIONS
from ml.config import Config
from ml.data.image import load_rgb, resize_longest_side
from ml.data.transforms import build_eval_transform
from ml.explain.gradcam import GradCAM, resolve_target_layer
from ml.explain.visualize import make_overlay, save_rgb
from ml.models.factory import CheckpointError, LoadedModel, load_checkpoint
from ml.utils.device import resolve_device


class ModelNotReadyError(RuntimeError):
    """No checkpoint is available to serve predictions."""


@dataclass(frozen=True)
class Probability:
    label: str
    probability: float


@dataclass(frozen=True)
class PredictionOutput:
    label: str
    confidence: float
    probabilities: tuple[Probability, ...]
    top_two: tuple[Probability, ...]
    heatmap_path: Path
    preview_path: Path
    elapsed_ms: float


class InferenceService:
    def __init__(self, config: Config, *, checkpoint: Path, reports_dir: Path) -> None:
        self._config = config
        self._checkpoint = checkpoint
        self._reports_dir = reports_dir
        self.device = resolve_device(config.inference.device)
        self._loaded: LoadedModel | None = None
        self._gradcam: GradCAM | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ state
    @property
    def reports_dir(self) -> Path:
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        return self._reports_dir

    @property
    def checkpoint_path(self) -> Path:
        return self._checkpoint

    @property
    def max_upload_bytes(self) -> int:
        return self._config.inference.max_upload_mb * 1024 * 1024

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    def load(self) -> LoadedModel:
        with self._lock:
            return self._load_locked()

    def _load_locked(self) -> LoadedModel:
        if self._loaded is not None:
            return self._loaded
        try:
            loaded = load_checkpoint(self._checkpoint, self.device)
            layer, layer_name = resolve_target_layer(
                loaded.model, self._config.explain.target_layer
            )
        except CheckpointError as exc:
            raise ModelNotReadyError(str(exc)) from exc

        self._gradcam = GradCAM(loaded.model, layer, layer_name)
        self._loaded = loaded
        return loaded

    def info(self) -> dict[str, Any]:
        loaded = self._loaded
        return {
            "name": loaded.model_name if loaded else self._config.model.name,
            "checkpoint": str(self._checkpoint),
            "image_size": loaded.image_size if loaded else self._config.data.image_size,
            "device": str(self.device),
            "class_names": list(loaded.class_names) if loaded else list(self._config.data.class_names),
            "loaded": loaded is not None,
            "validation_metrics": loaded.metrics if loaded else None,
        }

    # -------------------------------------------------------------- inference
    def predict(self, image_path: Path, job_dir: Path) -> PredictionOutput:
        started = time.perf_counter()

        with self._lock:
            loaded = self._load_locked()
            gradcam = self._gradcam
            if gradcam is None:  # defensive; _load_locked always sets it
                raise ModelNotReadyError("Grad-CAM layer was not initialised")

            image_rgb = load_rgb(image_path)
            transform = build_eval_transform(loaded.image_size)
            tensor = transform(image=image_rgb)["image"].unsqueeze(0).to(self.device)

            result = gradcam(tensor)
            probabilities = result.probabilities

            # Keep artifacts reasonably sized: 1200px is plenty for UI + PDF.
            preview = resize_longest_side(image_rgb, 1200)
            overlay = make_overlay(preview, result.heatmap, self._config.explain.alpha)
            heatmap_path = save_rgb(overlay, job_dir / "heatmap.png")
            preview_path = save_rgb(preview, job_dir / "preview.png")

        ranked = sorted(
            (
                Probability(label=label, probability=round(float(probabilities[index]), 6))
                for index, label in enumerate(loaded.class_names)
            ),
            key=lambda item: item.probability,
            reverse=True,
        )
        if not ranked:
            raise RuntimeError("Model returned no class probabilities")

        return PredictionOutput(
            label=ranked[0].label,
            confidence=ranked[0].probability,
            probabilities=tuple(ranked),
            top_two=tuple(ranked[:2]),
            heatmap_path=heatmap_path,
            preview_path=preview_path,
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
        )

    @staticmethod
    def limitations() -> tuple[str, ...]:
        return LIMITATIONS

    @staticmethod
    def disclaimer() -> str:
        return DISCLAIMER

    def model_summary(self) -> dict[str, Any]:
        return self.info()

    def shutdown(self) -> None:
        with self._lock:
            if self._gradcam is not None:
                self._gradcam.close()
                self._gradcam = None
            self._loaded = None


__all__ = [
    "InferenceService",
    "ModelNotReadyError",
    "PredictionOutput",
    "Probability",
]
