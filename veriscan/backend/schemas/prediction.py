"""Typed API contracts (Pydantic v2).

The frontend mirrors these shapes in ``frontend/lib/types.ts``. Keep them in
sync when adding fields.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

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
    status: Literal["loaded", "unavailable"]
    unavailable_reason: str | None = None
    validation_metrics: dict[str, Any] | None = None


class DetectorPrediction(BaseModel):
    status: Literal["loaded", "unavailable"]
    label: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    probabilities: list[ClassProbability] = Field(default_factory=list)
    top_two: list[ClassProbability] = Field(default_factory=list)
    heatmap_url: str | None = None
    unavailable_reason: str | None = None
    model: ModelSummary


class DetectorHealth(BaseModel):
    status: Literal["loaded", "unavailable"]
    loaded: bool
    checkpoint: str
    class_names: list[str]
    unavailable_reason: str | None = None


class ModelRegistrySummary(BaseModel):
    detectors: dict[str, ModelSummary]


class PredictionResponse(BaseModel):
    job_id: str
    created_at: datetime
    filename: str
    detectors: dict[str, DetectorPrediction]
    preview_url: str
    report_url: str
    metadata: MetadataSummary
    elapsed_ms: float
    limitations: list[str]
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    detectors: dict[str, DetectorHealth]


class ErrorResponse(BaseModel):
    detail: str
