"""Health and model metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app import __version__
from backend.app.dependencies import get_inference_service
from backend.schemas import HealthResponse, ModelRegistrySummary, ModelSummary
from backend.services.inference import InferenceService

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(service: InferenceService = Depends(get_inference_service)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        detectors={
            name: {
                "status": info["status"],
                "loaded": info["loaded"],
                "checkpoint": info["checkpoint"],
                "class_names": info["class_names"],
                "unavailable_reason": info["unavailable_reason"],
            }
            for name, info in service.info().items()
        },
        device=str(service.device),
    )


@router.get("/model", response_model=ModelRegistrySummary)
def model_summary(
    service: InferenceService = Depends(get_inference_service),
) -> ModelRegistrySummary:
    return ModelRegistrySummary(
        detectors={
            name: ModelSummary(**info)
            for name, info in service.info().items()
        }
    )
