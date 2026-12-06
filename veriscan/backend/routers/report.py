"""Artifact downloads: PDF report, Grad-CAM heatmap, preview."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from backend.app.dependencies import get_inference_service
from backend.services.inference import InferenceService
from backend.services.reporting import ReportData, build_report
from backend.services.storage import JobNotFoundError, read_prediction, resolve_job_dir

LOGGER = logging.getLogger("veriscan.api")
router = APIRouter(tags=["artifacts"])


def _job_dir(service: InferenceService, job_id: str) -> Path:
    try:
        return resolve_job_dir(service.reports_dir, job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Prediction not found") from exc


@router.get("/predictions/{job_id}/report", responses={200: {"content": {"application/pdf": {}}}})
def download_report(
    job_id: str,
    service: InferenceService = Depends(get_inference_service),
) -> FileResponse:
    job_dir = _job_dir(service, job_id)
    payload = read_prediction(job_dir)
    if payload is None:
        raise HTTPException(status_code=404, detail="Prediction not found")

    report_path = job_dir / "report.pdf"
    if not report_path.is_file():
        try:
            build_report(_report_data(payload, job_dir), report_path)
        except Exception as exc:
            LOGGER.exception("Report generation failed for job %s", job_id)
            raise HTTPException(status_code=500, detail="Could not generate report") from exc

    return FileResponse(
        report_path,
        media_type="application/pdf",
        filename=f"veriscan_report_{job_id}.pdf",
    )


@router.get("/predictions/{job_id}/heatmap")
def get_heatmap(
    job_id: str,
    service: InferenceService = Depends(get_inference_service),
) -> FileResponse:
    path = _job_dir(service, job_id) / "ai_generated_heatmap.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(path, media_type="image/png")


@router.get("/predictions/{job_id}/heatmap/{detector_name}")
def get_detector_heatmap(
    job_id: str,
    detector_name: str,
    service: InferenceService = Depends(get_inference_service),
) -> FileResponse:
    if detector_name not in {"ai_generated", "manipulated"}:
        raise HTTPException(status_code=404, detail="Heatmap not found")
    path = _job_dir(service, job_id) / f"{detector_name}_heatmap.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(path, media_type="image/png")


@router.get("/predictions/{job_id}/preview")
def get_preview(
    job_id: str,
    service: InferenceService = Depends(get_inference_service),
) -> FileResponse:
    path = _job_dir(service, job_id) / "preview.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path, media_type="image/png")


def _report_data(payload: dict, job_dir: Path) -> ReportData:
    detectors = {}
    for name, result in payload["detectors"].items():
        detectors[name] = {
            "status": result["status"],
            "label": result.get("label"),
            "confidence": result.get("confidence"),
            "threshold": result["threshold"],
            "probabilities": result.get("probabilities", []),
            "unavailable_reason": result.get("unavailable_reason"),
            "heatmap_path": (
                job_dir / f"{name}_heatmap.png"
                if result.get("heatmap_url")
                else None
            ),
            "model": dict(result["model"]),
        }
    return ReportData(
        job_id=str(payload["job_id"]),
        created_at=str(payload["created_at"]),
        filename=str(payload["filename"]),
        detectors=detectors,
        preview_path=job_dir / "preview.png",
        metadata=dict(payload["metadata"]),
        limitations=[str(item) for item in payload.get("limitations", [])],
        disclaimer=str(payload.get("disclaimer", "")),
    )
