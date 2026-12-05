"""Environment-driven API settings.

Environment variables use the ``VERISCAN_`` prefix, e.g.:

    VERISCAN_CONFIG_PATH=ml/configs/experiments/convnext_tiny.yaml
    VERISCAN_CHECKPOINT=ml/models/checkpoints/convnext_tiny_288/best.pt
    VERISCAN_REPORTS_DIR=reports
    VERISCAN_CORS_ORIGINS=http://localhost:3000
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERISCAN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    config_path: Path = PROJECT_ROOT / "ml/configs/experiments/efficientnet_b0.yaml"
    checkpoint: Path | None = None
    reports_dir: Path | None = None
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
