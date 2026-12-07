"""Independent model loading and single-image inference for each detector."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.services.limitations import DISCLAIMER, LIMITATIONS
from ml.config import Config
from ml.data.image import load_rgb, resize_longest_side
from ml.data.transforms import (
    build_eval_transform,
    build_feature_transform,
    image_seed,
)
from ml.explain.gradcam import GradCAM, GradCAMError, resolve_target_layer
from ml.explain.visualize import make_overlay, save_rgb
from ml.models.factory import CheckpointError, LoadedModel, load_checkpoint
from ml.utils.device import resolve_device

LOGGER = logging.getLogger("veriscan.inference")
DEFAULT_PRE_DOWNSCALE_SIZES: dict[str, int | None] = {
    "ai_generated": 32,
    "manipulated": None,
}

DETECTOR_CLASSES: dict[str, tuple[str, str]] = {
    "ai_generated": ("real", "ai_generated"),
    "manipulated": ("authentic", "manipulated"),
}


class ModelNotReadyError(RuntimeError):
    """A detector has no usable checkpoint."""


@dataclass(frozen=True)
class Probability:
    label: str
    probability: float


@dataclass(frozen=True)
class DetectorOutput:
    name: str
    status: str
    label: str | None
    confidence: float | None
    threshold: float
    probabilities: tuple[Probability, ...]
    top_two: tuple[Probability, ...]
    heatmap_path: Path | None
    unavailable_reason: str | None
    model: dict[str, Any]


@dataclass(frozen=True)
class PredictionOutput:
    detectors: dict[str, DetectorOutput]
    preview_path: Path
    elapsed_ms: float


class _Detector:
    def __init__(
        self,
        name: str,
        config: Config,
        checkpoint: Path,
        threshold: float,
        pre_downscale_size: int | None,
        jpeg_recompression: bool,
    ) -> None:
        self.name = name
        self.config = config
        self.checkpoint = checkpoint
        self.threshold = threshold
        self.pre_downscale_size = pre_downscale_size
        self.jpeg_recompression = jpeg_recompression
        self.device = resolve_device(config.inference.device)
        self.loaded: LoadedModel | None = None
        self.gradcam: GradCAM | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.loaded is not None

    def load(self) -> None:
        with self._lock:
            if self.loaded is not None:
                return
            try:
                loaded = load_checkpoint(self.checkpoint, self.device)
                expected = DETECTOR_CLASSES[self.name]
                if loaded.class_names != expected:
                    raise ModelNotReadyError(
                        f"{self.name} checkpoint classes must be {list(expected)}, "
                        f"got {list(loaded.class_names)}"
                    )
                layer, layer_name = resolve_target_layer(
                    loaded.model, self.config.explain.target_layer
                )
                gradcam = GradCAM(loaded.model, layer, layer_name)
            except (CheckpointError, GradCAMError, ModelNotReadyError) as exc:
                self.error = str(exc)
                LOGGER.warning("Detector %s unavailable: %s", self.name, exc)
                return

            self.loaded = loaded
            self.gradcam = gradcam
            self.error = None

    def info(self) -> dict[str, Any]:
        loaded = self.loaded
        return {
            "name": loaded.model_name if loaded else self.config.model.name,
            "checkpoint": str(self.checkpoint),
            "image_size": loaded.image_size if loaded else self.config.data.image_size,
            "device": str(self.device),
            "class_names": list(loaded.class_names) if loaded else list(DETECTOR_CLASSES[self.name]),
            "loaded": loaded is not None,
            "status": "loaded" if loaded is not None else "unavailable",
            "unavailable_reason": None if loaded is not None else self.error,
            "validation_metrics": loaded.metrics if loaded else None,
        }

    def predict(self, image_rgb: Any, job_dir: Path) -> DetectorOutput:
        self.load()
        model_info = self.info()
        loaded = self.loaded
        gradcam = self.gradcam
        if loaded is None or gradcam is None:
            return DetectorOutput(
                name=self.name,
                status="unavailable",
                label=None,
                confidence=None,
                threshold=self.threshold,
                probabilities=(),
                top_two=(),
                heatmap_path=None,
                unavailable_reason=self.error or "Detector checkpoint is unavailable.",
                model=model_info,
            )

        with self._lock:
            if self.jpeg_recompression:
                transform = build_feature_transform(
                    self.config.data,
                    seed=image_seed(image_rgb),
                    pre_downscale_size=self.pre_downscale_size,
                    image_size=loaded.image_size,
                )
            else:
                transform = build_eval_transform(
                    loaded.image_size,
                    pre_downscale_size=self.pre_downscale_size,
                )
            tensor = transform(image=image_rgb)["image"].unsqueeze(0).to(self.device)
            result = gradcam(tensor)
            preview = resize_longest_side(image_rgb, 1200)
            overlay = make_overlay(preview, result.heatmap, self.config.explain.alpha)
            heatmap_path = save_rgb(overlay, job_dir / f"{self.name}_heatmap.png")

        ranked = sorted(
            (
                (label, float(result.probabilities[index]))
                for index, label in enumerate(loaded.class_names)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        if len(ranked) != 2:
            raise RuntimeError(f"Detector {self.name} returned {len(ranked)} class probabilities")

        top_label, top_probability = ranked[0]
        confidence = round(top_probability, 6)
        return DetectorOutput(
            name=self.name,
            status="loaded",
            label=top_label if top_probability >= self.threshold else "uncertain",
            confidence=confidence,
            threshold=self.threshold,
            probabilities=tuple(
                Probability(label=label, probability=round(probability, 6))
                for label, probability in ranked
            ),
            top_two=tuple(
                Probability(label=label, probability=round(probability, 6))
                for label, probability in ranked[:2]
            ),
            heatmap_path=heatmap_path,
            unavailable_reason=None,
            model=model_info,
        )

    def shutdown(self) -> None:
        with self._lock:
            if self.gradcam is not None:
                self.gradcam.close()
            self.gradcam = None
            self.loaded = None


class InferenceService:
    """Process-wide registry for the AI-generated and manipulated detectors."""

    def __init__(
        self,
        configs: dict[str, Config],
        *,
        checkpoints: dict[str, Path],
        thresholds: dict[str, float],
        reports_dir: Path,
        pre_downscale_sizes: dict[str, int | None] | None = None,
        jpeg_recompression: dict[str, bool] | None = None,
    ) -> None:
        expected_detectors = set(DETECTOR_CLASSES)
        if (
            set(configs) != expected_detectors
            or set(checkpoints) != expected_detectors
            or set(thresholds) != expected_detectors
        ):
            raise ValueError(
                f"Detector configs, checkpoints, and thresholds must be {list(DETECTOR_CLASSES)}"
            )
        if any(not 0.0 <= threshold <= 1.0 for threshold in thresholds.values()):
            raise ValueError("Detector thresholds must be in [0, 1]")
        if pre_downscale_sizes is None:
            pre_downscale_sizes = DEFAULT_PRE_DOWNSCALE_SIZES
        if jpeg_recompression is None:
            jpeg_recompression = {
                name: configs[name].data.jpeg_recompression
                for name in DETECTOR_CLASSES
            }
        if (
            set(pre_downscale_sizes) != expected_detectors
            or set(jpeg_recompression) != expected_detectors
        ):
            raise ValueError(
                f"Detector preprocessing options must be {list(DETECTOR_CLASSES)}"
            )
        if any(
            size is not None and size < 1
            for size in pre_downscale_sizes.values()
        ):
            raise ValueError("Pre-downscale sizes must be positive or None")
        self._detectors = {
            name: _Detector(
                name,
                configs[name],
                checkpoints[name],
                thresholds[name],
                pre_downscale_sizes[name],
                jpeg_recompression[name],
            )
            for name in DETECTOR_CLASSES
        }
        self._reports_dir = reports_dir

    @property
    def reports_dir(self) -> Path:
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        return self._reports_dir

    @property
    def device(self) -> str:
        return str(next(iter(self._detectors.values())).device)

    @property
    def max_upload_bytes(self) -> int:
        return min(
            detector.config.inference.max_upload_mb
            for detector in self._detectors.values()
        ) * 1024 * 1024

    @property
    def is_loaded(self) -> bool:
        return any(detector.is_loaded for detector in self._detectors.values())

    def load(self) -> dict[str, dict[str, Any]]:
        for detector in self._detectors.values():
            detector.load()
        return self.info()

    def info(self) -> dict[str, dict[str, Any]]:
        return {name: detector.info() for name, detector in self._detectors.items()}

    def predict(self, image_path: Path, job_dir: Path) -> PredictionOutput:
        started = time.perf_counter()
        image_rgb = load_rgb(image_path)
        preview = resize_longest_side(image_rgb, 1200)
        preview_path = save_rgb(preview, job_dir / "preview.png")
        results = {
            name: detector.predict(image_rgb, job_dir)
            for name, detector in self._detectors.items()
        }
        return PredictionOutput(
            detectors=results,
            preview_path=preview_path,
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
        )

    @staticmethod
    def limitations() -> tuple[str, ...]:
        return LIMITATIONS

    @staticmethod
    def disclaimer() -> str:
        return DISCLAIMER

    def model_summary(self) -> dict[str, dict[str, Any]]:
        return self.info()

    def shutdown(self) -> None:
        for detector in self._detectors.values():
            detector.shutdown()


__all__ = [
    "DETECTOR_CLASSES",
    "DetectorOutput",
    "InferenceService",
    "ModelNotReadyError",
    "PredictionOutput",
    "Probability",
]
