"""FastAPI application entry point.

Local development (from ``veriscan/``):

    uvicorn backend.app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app import API_PREFIX, __version__
from backend.app.dependencies import get_inference_service
from backend.app.settings import get_settings
from backend.routers import health, predict, report

LOGGER = logging.getLogger("veriscan.api")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    LOGGER.info("VeriScan AI API v%s starting", __version__)

    # Load eagerly so the first user request is fast, but keep the API up if the
    # checkpoint is missing so /health and /docs stay reachable.
    try:
        service = get_inference_service()
        loaded = service.load()
        LOGGER.info(
            "Model ready: %s (%s) on %s",
            loaded.model_name,
            loaded.checkpoint_path,
            service.device,
        )
    except Exception as exc:
        LOGGER.warning("Model not loaded at startup: %s", exc)

    yield

    try:
        get_inference_service().shutdown()
    except Exception:  # pragma: no cover - best-effort shutdown
        pass


app = FastAPI(
    title="VeriScan AI",
    description=(
        "Research prototype for screening images as authentic, AI-generated or "
        "manipulated. Outputs are probabilistic signals, not proof of authenticity."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(health.router, prefix=API_PREFIX)
app.include_router(predict.router, prefix=API_PREFIX)
app.include_router(report.router, prefix=API_PREFIX)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "VeriScan AI",
        "version": __version__,
        "api": API_PREFIX,
        "docs": "/docs",
        "disclaimer": "Screening tool. Not proof of authenticity.",
    }
