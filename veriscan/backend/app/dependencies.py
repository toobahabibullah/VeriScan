"""Dependency wiring for independent detector configurations and checkpoints."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from backend.app.settings import get_settings
from backend.services.inference import InferenceService
from ml.config import PROJECT_ROOT, Config, load_config


@lru_cache(maxsize=1)
def get_detector_configs() -> dict[str, Config]:
    settings = get_settings()
    return {
        "ai_generated": load_config(settings.ai_config_path),
        "manipulated": load_config(settings.manip_config_path),
    }


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    settings = get_settings()
    configs = get_detector_configs()
    checkpoints = {
        "ai_generated": _resolve(
            settings.ai_checkpoint or configs["ai_generated"].default_checkpoint()
        ),
        "manipulated": _resolve(
            settings.manip_checkpoint or configs["manipulated"].default_checkpoint()
        ),
    }
    reports_dir = settings.reports_dir or configs["ai_generated"].resolve_paths().reports
    return InferenceService(
        configs,
        checkpoints=checkpoints,
        thresholds={
            "ai_generated": settings.ai_threshold,
            "manipulated": settings.manip_threshold,
        },
        pre_downscale_sizes={
            "ai_generated": settings.ai_pre_downscale_size,
            "manipulated": settings.manip_pre_downscale_size,
        },
        jpeg_recompression={
            "ai_generated": settings.ai_jpeg_recompression,
            "manipulated": settings.manip_jpeg_recompression,
        },
        reports_dir=_resolve(reports_dir),
    )
