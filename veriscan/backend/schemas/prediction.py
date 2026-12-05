"""Typed API contracts (Pydantic v2).

The frontend mirrors these shapes in ``frontend/lib/types.ts``. Keep them in
sync when adding fields.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ClassProbability(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class MetadataHint(BaseModel):
    """Weak, easily forged metadata signal. Never evidence on its own."""

    field: str
    keyword: str
    value: str


class MetadataSummary(BaseModel):
    format: str
    width: int
    height: int
    mode: str
    size_bytes: int
    sha256: str
    has_exif: bool
    gps_present: bool
    has_icc_profile: bool
    exif: dict[str, str] = Field(default_factory=dict)
    hints: list[MetadataHint] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)


class ModelSummary(BaseModel):
    name: str
    checkpoint: str
    image_size: int
    device: str
    class_names: list[str]
    loaded: bool
    validation_metrics: dict[str, Any] | None = None


class PredictionResponse(BaseModel):
    job_id: str
    created_at: datetime
    filename: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: list[ClassProbability]
    top_two: list[ClassProbability]
    heatmap_url: str
    preview_url: str
    report_url: str
    metadata: MetadataSummary
    model: ModelSummary
    elapsed_ms: float
    limitations: list[str]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    device: str
    checkpoint: str


class ErrorResponse(BaseModel):
    detail: str
