"""Albumentations pipelines.

Forensic detection models are easy to fool into learning the *pipeline* rather
than the content: aggressive JPEG recompression, blur or color shifts can erase
the very artifacts that distinguish generated/manipulated images. The training
augmentation is therefore intentionally mild, and the evaluation transform is
deterministic.
"""

from __future__ import annotations

import hashlib
from typing import Any

import cv2
import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2

from ml.config import DataConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_seed(image: np.ndarray) -> int:
    digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
    return int.from_bytes(digest[:4], "big")


def build_train_transform(cfg: DataConfig) -> A.Compose:
    rotation_p = 0.5 if cfg.max_rotation > 0 else 0.0
    color_p = 0.5 if cfg.brightness_contrast > 0 else 0.0
    transforms: list[A.BasicTransform] = []
    if cfg.jpeg_recompression:
        transforms.append(
            A.ImageCompression(
                compression_type="jpeg",
                quality_range=(70, 95),
                p=1.0,
            )
        )
    transforms.extend(
        [
            A.RandomResizedCrop(
                size=(cfg.image_size, cfg.image_size),
                scale=(cfg.crop_scale_min, 1.0),
                ratio=(0.9, 1.1),
                p=1.0,
            ),
            A.HorizontalFlip(p=cfg.hflip_p),
            A.Rotate(
                limit=cfg.max_rotation,
                border_mode=cv2.BORDER_REFLECT_101,
                p=rotation_p,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=cfg.brightness_contrast,
                contrast_limit=cfg.brightness_contrast,
                p=color_p,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(
        transforms
    )


def build_eval_transform(
    image_size: int,
    *,
    pre_downscale_size: int | None = None,
) -> A.Compose:
    """Deterministic preprocessing shared by eval, Grad-CAM and the API."""
    transforms: list[A.BasicTransform] = []
    if pre_downscale_size is not None:
        if pre_downscale_size < 1:
            raise ValueError("pre_downscale_size must be >= 1")
        transforms.append(
            A.Resize(
                height=pre_downscale_size,
                width=pre_downscale_size,
                interpolation=cv2.INTER_AREA,
            )
        )
    transforms.extend(
        [
            A.Resize(
                height=image_size,
                width=image_size,
                interpolation=cv2.INTER_LINEAR,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms)


def build_feature_transform(
    cfg: DataConfig,
    *,
    seed: int | None = None,
    pre_downscale_size: int | None = None,
    image_size: int | None = None,
) -> A.Compose:
    """Feature-extraction preprocessing shared by train, validation and test."""
    target_size = cfg.image_size if image_size is None else image_size
    transforms: list[A.BasicTransform] = []
    if cfg.jpeg_recompression:
        transforms.append(
            A.ImageCompression(
                compression_type="jpeg",
                quality_range=(70, 95),
                p=1.0,
            )
        )
    if pre_downscale_size is not None:
        if pre_downscale_size < 1:
            raise ValueError("pre_downscale_size must be >= 1")
        transforms.append(
            A.Resize(
                height=pre_downscale_size,
                width=pre_downscale_size,
                interpolation=cv2.INTER_AREA,
            )
        )
    transforms.extend(
        [
            A.Resize(
                height=target_size,
                width=target_size,
                interpolation=cv2.INTER_LINEAR,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms, seed=seed)


class ImageSeededFeatureTransform:
    """Apply the same deterministic feature transform to an image everywhere."""

    def __init__(
        self,
        cfg: DataConfig,
        *,
        pre_downscale_size: int | None = None,
        image_size: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.pre_downscale_size = pre_downscale_size
        self.image_size = image_size

    def __call__(self, *, image: np.ndarray) -> dict[str, Any]:
        transform = build_feature_transform(
            self.cfg,
            seed=image_seed(image),
            pre_downscale_size=self.pre_downscale_size,
            image_size=self.image_size,
        )
        return transform(image=image)


def build_transform(cfg: DataConfig, *, train: bool) -> A.Compose:
    return build_train_transform(cfg) if train else build_eval_transform(cfg.image_size)
