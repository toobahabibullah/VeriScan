"""Dataset and DataLoader construction from manifest records."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from ml.data.manifest import ManifestRecord


class ManifestImageDataset(Dataset):
    """RGB images described by manifest records.

    ``include_path=True`` returns ``(tensor, label, relative_path)`` so the
    evaluation script can list mistakes with their filenames.
    """

    def __init__(
        self,
        records: Sequence[ManifestRecord],
        data_root: str | Path,
        transform: Callable[..., dict[str, Any]],
        class_to_idx: Mapping[str, int],
        *,
        include_path: bool = False,
    ) -> None:
        if not records:
            raise ValueError("ManifestImageDataset received zero records")
        self.records = list(records)
        self.data_root = Path(data_root)
        self.transform = transform
        self.class_to_idx = dict(class_to_idx)
        self.include_path = include_path

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Any:
        record = self.records[index]
        path = self.data_root / record.path
        try:
            with Image.open(path) as image:
                # Respect EXIF orientation before converting to RGB; phone
                # photos otherwise train the model on rotated content.
                image = ImageOps.exif_transpose(image)
                array = np.asarray(image.convert("RGB"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not read image: {path}") from exc

        tensor = self.transform(image=array)["image"]
        label = self.class_to_idx[record.label]
        if self.include_path:
            return tensor, label, record.path
        return tensor, label


def build_class_index(class_names: Sequence[str]) -> dict[str, int]:
    """Fixed label order: index i must always mean ``class_names[i]``."""
    return {name: index for index, name in enumerate(class_names)}


def _seed_worker(worker_id: int) -> None:
    # Albumentations uses Python's ``random``; torch seeds itself per worker.
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % (2**32))


def build_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    seed: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )
