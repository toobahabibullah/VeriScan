"""Heatmap rendering helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def make_overlay(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] heatmap over an RGB image at the image's resolution."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    height, width = image_rgb.shape[:2]
    if heatmap.shape[:2] != (height, width):
        heatmap = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)

    heat_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    colormap_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    colormap_rgb = cv2.cvtColor(colormap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 1.0 - alpha, colormap_rgb, alpha, 0.0)
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_rgb(array: np.ndarray, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(destination)
    return destination
