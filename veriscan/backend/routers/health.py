"""Health and model metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app import __version__
from backend.app.dependencies import get_inference_service
from backend.schemas import HealthResponse, ModelSummary
from backend.services.inference import InferenceService

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(service: InferenceService = Depends(get_inference_service)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        model_loaded=service.is_loaded,
        device=str(service.device),
        checkpoint=str(service.checkpoint_path),
    )


@router.get("/model", response_model=ModelSummary)
def model_summary(
    service: InferenceService = Depends(get_inference_service),
) -> ModelSummary:
    return ModelSummary(**service.info())
