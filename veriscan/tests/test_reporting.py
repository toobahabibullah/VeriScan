from pathlib import Path

from PIL import Image

from backend.services.reporting import ReportData, build_report


def _image(path: Path, color: tuple[int, int, int]) -> Path:
    Image.new("RGB", (320, 240), color=color).save(path)
    return path


def test_report_is_generated(tmp_path: Path) -> None:
    preview = _image(tmp_path / "preview.png", (30, 60, 90))
    ai_heatmap = _image(tmp_path / "ai_heatmap.png", (200, 80, 20))
    manipulation_heatmap = _image(tmp_path / "manipulation_heatmap.png", (20, 180, 80))

    data = ReportData(
        job_id="a" * 32,
        created_at="2026-11-14T10:00:00+00:00",
        filename="evidence image.png",
        detectors={
            "ai_generated": {
                "status": "loaded",
                "label": "uncertain",
                "confidence": 0.65,
                "threshold": 0.70,
                "probabilities": [
                    {"label": "ai_generated", "probability": 0.65},
                    {"label": "real", "probability": 0.35},
                ],
                "heatmap_path": ai_heatmap,
                "model": {
                    "name": "efficientnet_b0",
                    "checkpoint": "/tmp/cifake.pt",
                    "image_size": 32,
                    "device": "cpu",
                    "validation_metrics": {"macro_f1": 0.81, "accuracy": 0.84},
                },
            },
            "manipulated": {
                "status": "loaded",
                "label": "manipulated",
                "confidence": 0.76,
                "threshold": 0.70,
                "probabilities": [
                    {"label": "manipulated", "probability": 0.76},
                    {"label": "authentic", "probability": 0.24},
                ],
                "heatmap_path": manipulation_heatmap,
                "model": {
                    "name": "efficientnet_b0",
                    "checkpoint": "/tmp/casia.pt",
                    "image_size": 224,
                    "device": "cpu",
                    "validation_metrics": {"macro_f1": 0.78, "accuracy": 0.8},
                },
            },
        },
        preview_path=preview,
        metadata={
            "format": "PNG",
            "width": 320,
            "height": 240,
            "mode": "RGB",
            "size_bytes": 4096,
            "sha256": "f" * 64,
            "has_exif": False,
            "gps_present": False,
            "has_icc_profile": False,
            "exif": {"Software": "<unsafe & unescaped>"},
            "hints": [{"field": "parameters", "keyword": "stable diffusion", "value": "..."}],
            "observations": ["Decoded as PNG at 320x240px."],
        },
        limitations=["Screening only, not proof."],
        disclaimer="Research prototype, not evidence.",
    )

    output = build_report(data, tmp_path / "report.pdf")

    assert output.is_file()
    assert output.stat().st_size > 1000
    assert output.read_bytes()[:4] == b"%PDF"
