from dataclasses import replace

import albumentations as A
import numpy as np

from ml.config import DataConfig
from ml.data.transforms import build_train_transform


def test_jpeg_recompression_runs_for_both_classes() -> None:
    config = replace(
        DataConfig(),
        image_size=64,
        jpeg_recompression=True,
        max_rotation=0,
        brightness_contrast=0,
    )
    transform = build_train_transform(config)
    compression = transform.transforms[0]

    assert isinstance(compression, A.ImageCompression)
    assert isinstance(transform.transforms[1], A.RandomResizedCrop)
    assert compression.p == 1.0
    assert compression.quality_range == (70, 95)

    random = np.random.default_rng(42)
    for label in ("0", "1"):
        image = random.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
        compressed = compression(image=image)["image"]
        assert compressed.shape == image.shape, label
        assert not np.array_equal(compressed, image), label
