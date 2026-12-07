import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from backend.app import API_PREFIX
from backend.app.dependencies import get_inference_service
from backend.app.settings import Settings
from backend.routers import health, predict, report
from ml.config import PROJECT_ROOT, load_config
from ml.models.factory import CheckpointError, LoadedModel
from backend.services.inference import DETECTOR_CLASSES, InferenceService


class _TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.classifier = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.conv(inputs))
        return self.classifier(features.mean(dim=(2, 3)))


class _FixedGradCAM:
    def __init__(self, model: nn.Module, _target_layer: nn.Module, _layer_name: str) -> None:
        self.model = model

    def __call__(self, _image: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(
            probabilities=self.model.fixed_probabilities,
            heatmap=np.zeros((32, 32), dtype=np.float32),
        )

    def close(self) -> None:
        pass


def _service(
    tmp_path: Path,
    thresholds: dict[str, float] | None = None,
) -> InferenceService:
    configs = {
        "ai_generated": load_config(
            PROJECT_ROOT / "ml/configs/experiments/cifake_efficientnet_b0.yaml"
        ),
        "manipulated": load_config(
            PROJECT_ROOT / "ml/configs/experiments/casia2_cnn.yaml"
        ),
    }
    return InferenceService(
        configs,
        checkpoints={
            name: tmp_path / f"{name}.pt"
            for name in DETECTOR_CLASSES
        },
        thresholds=thresholds or {name: 0.70 for name in DETECTOR_CLASSES},
        reports_dir=tmp_path / "reports",
    )


def test_missing_detector_is_unavailable_without_blocking_other_detector(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = _service(tmp_path, {name: 0.0 for name in DETECTOR_CLASSES})

    def load_one(path: Path, _device: torch.device) -> LoadedModel:
        name = path.stem
        if name == "manipulated":
            raise CheckpointError("missing manipulation checkpoint")
        return LoadedModel(
            model=_TinyCNN(),
            class_names=DETECTOR_CLASSES[name],
            model_name="test_cnn",
            image_size=32,
            checkpoint_path=path,
            metrics={},
            epoch=1,
        )

    monkeypatch.setattr("backend.services.inference.load_checkpoint", load_one)
    source = tmp_path / "source.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(source)
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    result = service.predict(source, job_dir)

    assert result.detectors["ai_generated"].status == "loaded"
    assert result.detectors["ai_generated"].label in {"real", "ai_generated"}
    assert result.detectors["ai_generated"].heatmap_path == job_dir / "ai_generated_heatmap.png"
    assert result.detectors["ai_generated"].heatmap_path.is_file()
    assert result.detectors["manipulated"].status == "unavailable"
    assert result.detectors["manipulated"].label is None
    assert result.detectors["manipulated"].heatmap_path is None
    assert result.detectors["manipulated"].unavailable_reason == (
        "missing manipulation checkpoint"
    )
    assert (job_dir / "preview.png").is_file()
    service.shutdown()


def test_two_detectors_save_separate_results_and_heatmaps(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = _service(tmp_path, {name: 0.0 for name in DETECTOR_CLASSES})

    def load_both(path: Path, _device: torch.device) -> LoadedModel:
        name = path.stem
        return LoadedModel(
            model=_TinyCNN(),
            class_names=DETECTOR_CLASSES[name],
            model_name="test_cnn",
            image_size=32,
            checkpoint_path=path,
            metrics={},
            epoch=1,
        )

    monkeypatch.setattr("backend.services.inference.load_checkpoint", load_both)
    source = tmp_path / "source.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(source)
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    result = service.predict(source, job_dir)

    assert set(result.detectors) == set(DETECTOR_CLASSES)
    for name, classes in DETECTOR_CLASSES.items():
        detector = result.detectors[name]
        assert detector.status == "loaded"
        assert detector.label in classes
        assert {item.label for item in detector.probabilities} == set(classes)
        assert detector.heatmap_path == job_dir / f"{name}_heatmap.png"
        assert detector.heatmap_path.is_file()
    service.shutdown()


def test_prediction_api_persists_both_unavailable_statuses_and_report(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path, {name: 0.0 for name in DETECTOR_CLASSES})
    app = FastAPI()
    app.include_router(health.router, prefix=API_PREFIX)
    app.include_router(predict.router, prefix=API_PREFIX)
    app.include_router(report.router, prefix=API_PREFIX)
    app.dependency_overrides[get_inference_service] = lambda: service
    source = tmp_path / "source.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(source)

    with TestClient(app) as client:
        health_response = client.get(f"{API_PREFIX}/health")
        model_response = client.get(f"{API_PREFIX}/model")
        prediction_response = client.post(
            f"{API_PREFIX}/predictions",
            files={"file": ("source.png", source.read_bytes(), "image/png")},
        )

        assert health_response.status_code == 200
        assert set(health_response.json()["detectors"]) == set(DETECTOR_CLASSES)
        assert model_response.status_code == 200
        assert set(model_response.json()["detectors"]) == set(DETECTOR_CLASSES)
        assert prediction_response.status_code == 201
        payload = prediction_response.json()
        assert set(payload["detectors"]) == set(DETECTOR_CLASSES)
        assert all(
            result["status"] == "unavailable"
            and result["label"] is None
            and result["heatmap_url"] is None
            for result in payload["detectors"].values()
        )
        stored = service.reports_dir / payload["job_id"] / "prediction.json"
        assert stored.is_file()
        stored_payload = json.loads(stored.read_text(encoding="utf-8"))
        assert set(stored_payload["detectors"]) == set(DETECTOR_CLASSES)

        pdf_response = client.get(payload["report_url"])
        assert pdf_response.status_code == 200
        assert pdf_response.content.startswith(b"%PDF")


def test_prediction_api_returns_both_heatmaps(
    tmp_path: Path,
    monkeypatch,
) -> None:
    service = _service(tmp_path, {name: 0.0 for name in DETECTOR_CLASSES})

    def load_both(path: Path, _device: torch.device) -> LoadedModel:
        name = path.stem
        return LoadedModel(
            model=_TinyCNN(),
            class_names=DETECTOR_CLASSES[name],
            model_name="test_cnn",
            image_size=32,
            checkpoint_path=path,
            metrics={},
            epoch=1,
        )

    monkeypatch.setattr("backend.services.inference.load_checkpoint", load_both)
    app = FastAPI()
    app.include_router(predict.router, prefix=API_PREFIX)
    app.include_router(report.router, prefix=API_PREFIX)
    app.dependency_overrides[get_inference_service] = lambda: service
    source = tmp_path / "source.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(source)

    with TestClient(app) as client:
        prediction_response = client.post(
            f"{API_PREFIX}/predictions",
            files={"file": ("source.png", source.read_bytes(), "image/png")},
        )
        assert prediction_response.status_code == 201
        payload = prediction_response.json()
        for name, classes in DETECTOR_CLASSES.items():
            detector = payload["detectors"][name]
            assert detector["status"] == "loaded"
            assert detector["label"] in classes
            assert len(detector["probabilities"]) == 2
            assert detector["heatmap_url"].endswith(f"/heatmap/{name}")
            heatmap_response = client.get(detector["heatmap_url"])
            assert heatmap_response.status_code == 200
            assert heatmap_response.headers["content-type"] == "image/png"

        report_response = client.get(payload["report_url"])
        assert report_response.status_code == 200
        assert report_response.content.startswith(b"%PDF")


def test_detector_threshold_marks_below_as_uncertain_and_keeps_raw_probabilities(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def load_fixed(path: Path, _device: torch.device) -> LoadedModel:
        name = path.stem
        model = _TinyCNN()
        model.fixed_probabilities = np.array(
            [0.35, 0.65] if name == "ai_generated" else [0.40, 0.60],
            dtype=np.float32,
        )
        return LoadedModel(
            model=model,
            class_names=DETECTOR_CLASSES[name],
            model_name="test_cnn",
            image_size=32,
            checkpoint_path=path,
            metrics={},
            epoch=1,
        )

    monkeypatch.setattr("backend.services.inference.load_checkpoint", load_fixed)
    monkeypatch.setattr("backend.services.inference.GradCAM", _FixedGradCAM)
    source = tmp_path / "source.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(source)

    below_service = _service(tmp_path / "below")
    app = FastAPI()
    app.include_router(predict.router, prefix=API_PREFIX)
    app.dependency_overrides[get_inference_service] = lambda: below_service

    with TestClient(app) as client:
        response = client.post(
            f"{API_PREFIX}/predictions",
            files={"file": ("source.png", source.read_bytes(), "image/png")},
        )
    assert response.status_code == 201
    results = response.json()["detectors"]
    for name in DETECTOR_CLASSES:
        output = results[name]
        assert output["label"] == "uncertain"
        assert output["threshold"] == 0.70
        assert {item["label"] for item in output["probabilities"]} == set(
            DETECTOR_CLASSES[name]
        )
    assert results["ai_generated"]["confidence"] == 0.65
    assert {
        item["label"]: item["probability"]
        for item in results["ai_generated"]["probabilities"]
    } == {"real": 0.35, "ai_generated": 0.65}
    stored = (
        below_service.reports_dir
        / response.json()["job_id"]
        / "prediction.json"
    )
    assert json.loads(stored.read_text(encoding="utf-8"))["detectors"]["ai_generated"]["label"] == "uncertain"
    below_service.shutdown()


def test_detector_above_threshold_keeps_predicted_class(
    tmp_path: Path,
    monkeypatch,
) -> None:
    def load_fixed(path: Path, _device: torch.device) -> LoadedModel:
        name = path.stem
        model = _TinyCNN()
        model.fixed_probabilities = np.array(
            [0.35, 0.65] if name == "ai_generated" else [0.40, 0.60],
            dtype=np.float32,
        )
        return LoadedModel(
            model=model,
            class_names=DETECTOR_CLASSES[name],
            model_name="test_cnn",
            image_size=32,
            checkpoint_path=path,
            metrics={},
            epoch=1,
        )

    monkeypatch.setattr("backend.services.inference.load_checkpoint", load_fixed)
    monkeypatch.setattr("backend.services.inference.GradCAM", _FixedGradCAM)
    source = tmp_path / "source.png"
    Image.fromarray(np.full((32, 32, 3), 127, dtype=np.uint8)).save(source)
    service = _service(tmp_path / "above", {"ai_generated": 0.60, "manipulated": 0.59})
    job_dir = tmp_path / "above-job"
    job_dir.mkdir()

    result = service.predict(source, job_dir)

    assert result.detectors["ai_generated"].label == "ai_generated"
    assert result.detectors["manipulated"].label == "manipulated"
    assert result.detectors["ai_generated"].confidence == 0.65
    assert result.detectors["manipulated"].confidence == 0.60
    service.shutdown()


def test_detector_settings_defaults_and_environment_overrides(monkeypatch) -> None:
    settings = Settings()

    assert settings.ai_threshold == 0.70
    assert settings.manip_threshold == 0.70
    assert settings.ai_pre_downscale_size == 32
    assert settings.manip_pre_downscale_size is None
    assert settings.ai_jpeg_recompression is False
    assert settings.manip_jpeg_recompression is True

    monkeypatch.setenv("VERISCAN_AI_THRESHOLD", "0.63")
    monkeypatch.setenv("VERISCAN_MANIP_THRESHOLD", "0.82")
    monkeypatch.setenv("VERISCAN_AI_PRE_DOWNSCALE_SIZE", "48")
    monkeypatch.setenv("VERISCAN_MANIP_JPEG_RECOMPRESSION", "false")
    configured = Settings()
    assert configured.ai_threshold == 0.63
    assert configured.manip_threshold == 0.82
    assert configured.ai_pre_downscale_size == 48
    assert configured.manip_jpeg_recompression is False
