"""Environment-driven API settings.

Environment variables use the ``VERISCAN_`` prefix, e.g.:

    VERISCAN_AI_CONFIG_PATH=ml/configs/experiments/cifake_efficientnet_b0.yaml
    VERISCAN_AI_CHECKPOINT=ml/models/checkpoints/cifake_efficientnet_b0/best.pt
    VERISCAN_MANIP_CONFIG_PATH=ml/configs/experiments/casia2_cnn.yaml
    VERISCAN_MANIP_CHECKPOINT=ml/models/checkpoints/casia2_cnn/best.pt
    VERISCAN_REPORTS_DIR=reports
    VERISCAN_CORS_ORIGINS=http://localhost:3000
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ml.config import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERISCAN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ai_config_path: Path = PROJECT_ROOT / "ml/configs/experiments/cifake_efficientnet_b0.yaml"
    manip_config_path: Path = PROJECT_ROOT / "ml/configs/experiments/casia2_cnn.yaml"
    ai_checkpoint: Path | None = None
    manip_checkpoint: Path | None = None
    ai_pre_downscale_size: int | None = Field(default=32, ge=1)
    manip_pre_downscale_size: int | None = Field(default=None, ge=1)
    ai_jpeg_recompression: bool = False
    manip_jpeg_recompression: bool = True
    ai_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    manip_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    reports_dir: Path | None = None
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
