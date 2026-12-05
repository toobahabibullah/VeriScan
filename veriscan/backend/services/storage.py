"""Job directory management and atomic prediction persistence."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import UploadFile

from ml.utils.jsonio import read_json, write_json

JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


class UploadTooLargeError(ValueError):
    """Upload exceeded ``inference.max_upload_mb``."""


class JobNotFoundError(KeyError):
    """No job directory exists for the requested id."""


def create_job_dir(reports_dir: Path) -> tuple[str, Path]:
    job_id = uuid.uuid4().hex
    job_dir = reports_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    return job_id, job_dir


def resolve_job_dir(reports_dir: Path, job_id: str) -> Path:
    """Resolve a job id safely; rejects anything that could escape reports_dir."""
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise JobNotFoundError(job_id)
    job_dir = reports_dir / job_id
    if not job_dir.is_dir():
        raise JobNotFoundError(job_id)
    return job_dir


async def save_upload(upload: UploadFile, job_dir: Path, max_bytes: int) -> Path:
    """Stream an upload to disk with a hard size cap."""
    destination = job_dir / "source.bin"
    written = 0
    with destination.open("wb") as stream:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                limit_mb = max_bytes / (1024 * 1024)
                raise UploadTooLargeError(
                    f"File exceeds the {limit_mb:g} MB limit."
                )
            stream.write(chunk)
    if written == 0:
        raise UploadTooLargeError("Uploaded file is empty.")
    return destination


def write_prediction(job_dir: Path, payload: dict) -> None:
    write_json(job_dir / "prediction.json", payload)


def read_prediction(job_dir: Path) -> dict | None:
    path = job_dir / "prediction.json"
    return read_json(path) if path.is_file() else None
