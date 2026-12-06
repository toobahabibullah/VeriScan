"""Prediction endpoints: upload, run inference, persist the result."""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app import API_PREFIX
from backend.app.dependencies import get_inference_service
from backend.schemas import (
    ClassProbability,
    DetectorPrediction,
    MetadataHint as MetadataHintSchema,
    MetadataSummary,
    ModelSummary,
    PredictionResponse,
)
from backend.services.inference import InferenceService
from backend.services.limitations import DISCLAIMER, LIMITATIONS
from backend.services.metadata import ImageMetadata, InvalidImageError, inspect_image
from backend.services.storage import (
    JobNotFoundError,
    UploadTooLargeError,
    create_job_dir,
    read_prediction,
    resolve_job_dir,
    save_upload,
    write_prediction,
)

LOGGER = logging.getLogger("veriscan.api")
router = APIRouter(tags=["predictions"])


def _safe_filename(raw: str | None) -> str:
    name = (raw or "upload").replace("\\", "/").rsplit("/", 1)[-1].strip()
    return name[:200] or "upload"


def _artifact_url(job_id: str, artifact: str) -> str:
    return f"{API_PREFIX}/predictions/{job_id}/{artifact}"


@router.post(
    "/predictions",
    response_model=PredictionResponse,
    status_code=201,
    responses={
        413: {"description": "Upload exceeds inference.max_upload_mb"},
        415: {"description": "Unsupported or corrupt image"},
    },
)
async def create_prediction(
    file: UploadFile = File(..., description="Image to screen (JPEG, PNG, WEBP, BMP, TIFF)"),
    service: InferenceService = Depends(get_inference_service),
) -> PredictionResponse:
    filename = _safe_filename(file.filename)
    job_id, job_dir = create_job_dir(service.reports_dir)

    try:
        stored_path = await save_upload(file, job_dir, service.max_upload_bytes)
        metadata = await run_in_threadpool(inspect_image, stored_path)
        prediction = await run_in_threadpool(service.predict, stored_path, job_dir)

        detector_results = {
            name: DetectorPrediction(
                status=result.status,
                label=result.label,
                confidence=result.confidence,
                threshold=result.threshold,
                probabilities=[
                    ClassProbability(label=item.label, probability=item.probability)
                    for item in result.probabilities
                ],
                top_two=[
                    ClassProbability(label=item.label, probability=item.probability)
                    for item in result.top_two
                ],
                heatmap_url=(
                    _artifact_url(job_id, f"heatmap/{name}")
                    if result.heatmap_path is not None
                    else None
                ),
                unavailable_reason=result.unavailable_reason,
                model=ModelSummary(**result.model),
            )
            for name, result in prediction.detectors.items()
        }
        response = PredictionResponse(
            job_id=job_id,
            created_at=datetime.now(timezone.utc),
            filename=filename,
            detectors=detector_results,
            preview_url=_artifact_url(job_id, "preview"),
            report_url=_artifact_url(job_id, "report"),
            metadata=_metadata_summary(metadata),
            elapsed_ms=prediction.elapsed_ms,
            limitations=list(LIMITATIONS),
            disclaimer=DISCLAIMER,
        )

        # Persist now; the PDF is generated lazily on first download.
        await run_in_threadpool(write_prediction, job_dir, response.model_dump(mode="json"))
        return response

    except UploadTooLargeError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidImageError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except BaseException:
        # Client disconnect / unexpected failure: never leave a partial job behind.
        shutil.rmtree(job_dir, ignore_errors=True)
        raise


@router.get("/predictions/{job_id}", response_model=PredictionResponse)
def get_prediction(
    job_id: str,
    service: InferenceService = Depends(get_inference_service),
) -> PredictionResponse:
    try:
        job_dir = resolve_job_dir(service.reports_dir, job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Prediction not found") from exc

    payload = read_prediction(job_dir)
    if payload is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return PredictionResponse.model_validate(payload)


def _metadata_summary(metadata: ImageMetadata) -> MetadataSummary:
    return MetadataSummary(
        format=metadata.format,
        width=metadata.width,
        height=metadata.height,
        mode=metadata.mode,
        size_bytes=metadata.size_bytes,
        sha256=metadata.sha256,
        has_exif=metadata.has_exif,
        gps_present=metadata.gps_present,
        has_icc_profile=metadata.has_icc_profile,
        exif=metadata.exif,
        hints=[
            MetadataHintSchema(field=hint.field, keyword=hint.keyword, value=hint.value)
            for hint in metadata.hints
        ],
        observations=list(metadata.observations),
    )
