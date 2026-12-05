"""Image loading helpers shared by training, evaluation and inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an RGB ``uint8`` array, honouring EXIF orientation."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(image)


def resize_longest_side(array: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale for previews/PDFs while preserving aspect ratio."""
    height, width = array.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1.0:
        return array
    return cv2.resize(
        array,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
