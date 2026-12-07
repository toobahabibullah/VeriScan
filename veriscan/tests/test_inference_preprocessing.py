from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch

from ml.config import DataConfig, load_config
from ml.data.transforms import (
    ImageSeededFeatureTransform,
    build_eval_transform,
    build_feature_transform,
    image_seed,
)


ROOT = Path(__file__).parents[1]


def test_ai_pre_downscale_uses_area_then_training_resize() -> None:
    image = np.random.default_rng(42).integers(
        0, 256, size=(32, 32, 3), dtype=np.uint8
    )
    training = build_feature_transform(DataConfig(image_size=224), seed=42)
    inference = build_eval_transform(224, pre_downscale_size=32)

    assert isinstance(inference.transforms[0], A.Resize)
    assert inference.transforms[0].interpolation == cv2.INTER_AREA
    assert isinstance(inference.transforms[1], A.Resize)
    assert inference.transforms[1].interpolation == cv2.INTER_LINEAR
    assert torch.equal(
        training(image=image)["image"],
        inference(image=image)["image"],
    )


def test_casia_inference_uses_seeded_training_compression_and_resize() -> None:
    config = load_config(ROOT / "ml/configs/experiments/casia2_light.yaml")
    image = np.random.default_rng(7).integers(
        0, 256, size=(90, 150, 3), dtype=np.uint8
    )
    first = build_feature_transform(config.data, seed=123)
    second = build_feature_transform(config.data, seed=123)
    training = ImageSeededFeatureTransform(config.data)

    compression, resize = first.transforms[:2]
    assert isinstance(compression, A.ImageCompression)
    assert compression.p == 1.0
    assert compression.quality_range == (70, 95)
    assert isinstance(resize, A.Resize)
    assert resize.height == resize.width == 224
    assert resize.interpolation == cv2.INTER_LINEAR
    assert len(first.transforms) == 4
    assert torch.equal(
        first(image=image)["image"],
        second(image=image)["image"],
    )
    assert torch.equal(
        training(image=image)["image"],
        build_feature_transform(config.data, seed=image_seed(image))(image=image)[
            "image"
        ],
    )
