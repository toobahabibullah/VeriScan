from pathlib import Path

from PIL import Image

from backend.services.reporting import ReportData, build_report


def _image(path: Path, color: tuple[int, int, int]) -> Path:
    Image.new("RGB", (320, 240), color=color).save(path)
    return path


def test_report_is_generated(tmp_path: Path) -> None:
    preview = _image(tmp_path / "preview.png", (30, 60, 90))
    heatmap = _image(tmp_path / "heatmap.png", (200, 80, 20))

    data = ReportData(
        job_id="a" * 32,
        created_at="2026-11-14T10:00:00+00:00",
        filename="evidence image.png",
        label="ai_generated",
        confidence=0.912,
        probabilities=[
            ("ai_generated", 0.912),
            ("authentic", 0.051),
            ("manipulated", 0.037),
        ],
        preview_path=preview,
        heatmap_path=heatmap,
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
        model={
            "name": "efficientnet_b0",
            "checkpoint": "/tmp/best.pt",
            "image_size": 224,
            "device": "cpu",
            "validation_metrics": {"macro_f1": 0.81, "accuracy": 0.84},
        },
        limitations=["Screening only, not proof."],
        disclaimer="Research prototype, not evidence.",
    )

    output = build_report(data, tmp_path / "report.pdf")

    assert output.is_file()
    assert output.stat().st_size > 1000
    assert output.read_bytes()[:4] == b"%PDF"
