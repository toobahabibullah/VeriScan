from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from backend.services.metadata import InvalidImageError, inspect_image


def test_png_generator_hint_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    info = PngImagePlugin.PngInfo()
    info.add_text(
        "parameters",
        "masterpiece, city at night\nSteps: 30, Sampler: Euler a, "
        "Model: Stable Diffusion XL",
    )
    Image.new("RGB", (64, 48), color=(10, 20, 30)).save(path, pnginfo=info)

    metadata = inspect_image(path)

    assert metadata.format == "PNG"
    assert metadata.width == 64
    assert metadata.height == 48
    assert metadata.size_bytes > 0
    assert len(metadata.sha256) == 64
    assert any(hint.keyword == "stable diffusion" for hint in metadata.hints)
    assert any("keywords" in observation for observation in metadata.observations)


def test_plain_png_has_no_hints(tmp_path: Path) -> None:
    path = tmp_path / "plain.png"
    Image.new("RGB", (32, 32), color=(200, 100, 50)).save(path)

    metadata = inspect_image(path)

    assert metadata.hints == ()
    assert metadata.has_exif is False
    assert any("No EXIF" in observation for observation in metadata.observations)


def test_corrupt_upload_rejected(tmp_path: Path) -> None:
    path = tmp_path / "not-an-image.bin"
    path.write_bytes(b"this is not an image")
    with pytest.raises(InvalidImageError):
        inspect_image(path)
