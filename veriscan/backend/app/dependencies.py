"""Dependency wiring.

Config and model are cached: parsing YAML and loading weights on every request
would be wasteful, and the checkpoint is immutable for the life of the process.
"""

from __future__ import annotations

from functools import lru_cache

from backend.app.settings import get_settings
from backend.services.inference import InferenceService
from ml.config import PROJECT_ROOT, Config, load_config


@lru_cache(maxsize=1)
def get_app_config() -> Config:
    return load_config(get_settings().config_path)


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    settings = get_settings()
    cfg = get_app_config()

    checkpoint = settings.checkpoint or cfg.default_checkpoint()
    reports_dir = settings.reports_dir or cfg.resolve_paths().reports

    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    if not reports_dir.is_absolute():
        reports_dir = PROJECT_ROOT / reports_dir

    return InferenceService(cfg, checkpoint=checkpoint, reports_dir=reports_dir)
