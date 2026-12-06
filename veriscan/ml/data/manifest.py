"""Dataset manifest: validation, grouped stratified splitting and statistics.

A manifest is a CSV with the columns ``path,label,split,group_id,source``.
``path`` is relative to ``paths.data_root`` and always uses forward slashes, so
manifests created on Colab/Linux work on Windows.

Why ``group_id``: image forensic datasets contain near-duplicates (an image and
its manipulated variants, frames from the same video, augmented copies). If two
related images land in train and test, reported accuracy is optimistic. Every
record sharing a ``group_id`` is placed in the same split.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

REQUIRED_COLUMNS = ("path", "label", "split", "group_id")
OPTIONAL_COLUMNS = ("source",)
VALID_SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CLASS_FOLDER_ALIASES = {
    "ai_generated": ("FAKE",),
    "real": ("REAL",),
}


class ManifestError(ValueError):
    """Raised when a manifest is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class ManifestRecord:
    path: str
    label: str
    split: str
    group_id: str
    source: str = ""


# --------------------------------------------------------------------------- #
# Reading / validation
# --------------------------------------------------------------------------- #
def load_manifest(path: str | Path, class_names: Sequence[str]) -> list[ManifestRecord]:
    """Read and validate a manifest CSV.

    Validation is strict on purpose: a typo in a label would otherwise train a
    class that can never be predicted correctly.
    """
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ManifestError(
            f"Manifest not found: {manifest_path}. "
            "Build one with `python -m ml.data.build_manifest --config ...`."
        )

    allowed_labels = set(class_names)
    records: list[ManifestRecord] = []
    seen_paths: set[str] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ManifestError(
                f"Manifest {manifest_path} is missing column(s): {', '.join(missing)}. "
                f"Found: {', '.join(fieldnames) or '<empty file>'}"
            )

        for line_number, row in enumerate(reader, start=2):  # header = line 1
            if not any((value or "").strip() for value in row.values()):
                continue  # tolerate blank lines

            record_path = (row["path"] or "").strip().replace("\\", "/")
            label = (row["label"] or "").strip()
            split = (row["split"] or "").strip().lower()
            group_id = (row["group_id"] or "").strip() or record_path
            source = (row.get("source") or "").strip()

            where = f"{manifest_path}:{line_number}"
            if not record_path:
                raise ManifestError(f"{where}: empty path")
            if label not in allowed_labels:
                raise ManifestError(
                    f"{where}: label {label!r} is not in class_names {list(class_names)}"
                )
            if split not in VALID_SPLITS:
                raise ManifestError(
                    f"{where}: split {split!r} must be one of {list(VALID_SPLITS)}"
                )
            if record_path in seen_paths:
                raise ManifestError(f"{where}: duplicate path {record_path!r}")
            seen_paths.add(record_path)

            records.append(
                ManifestRecord(
                    path=record_path,
                    label=label,
                    split=split,
                    group_id=group_id,
                    source=source,
                )
            )

    if not records:
        raise ManifestError(f"Manifest {manifest_path} contains no rows")

    labels_present = {record.label for record in records}
    if labels_present != allowed_labels:
        missing_labels = sorted(allowed_labels - labels_present)
        raise ManifestError(
            f"Manifest has no samples for class(es): {', '.join(missing_labels)}"
        )

    return records


def records_for_split(records: Iterable[ManifestRecord], split: str) -> list[ManifestRecord]:
    return [record for record in records if record.split == split]


def find_group_leaks(records: Iterable[ManifestRecord]) -> dict[str, list[str]]:
    """Return groups whose records span more than one split (data leakage)."""
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for record in records:
        splits_by_group[record.group_id].add(record.split)
    return {
        group: sorted(splits)
        for group, splits in splits_by_group.items()
        if len(splits) > 1
    }


def count_missing_files(records: Iterable[ManifestRecord], data_root: str | Path) -> list[str]:
    root = Path(data_root)
    return [record.path for record in records if not (root / record.path).is_file()]


def dataset_stats(
    records: Iterable[ManifestRecord], class_names: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Counts per split and class, e.g. ``{"train": {"authentic": 120, ...}}``."""
    stats: dict[str, dict[str, int]] = {
        split: {label: 0 for label in class_names} for split in VALID_SPLITS
    }
    for record in records:
        stats[record.split][record.label] += 1
    return stats


# --------------------------------------------------------------------------- #
# Building a manifest from a class-per-folder tree
# --------------------------------------------------------------------------- #
def build_manifest(
    data_root: str | Path,
    output_csv: str | Path,
    class_names: Sequence[str],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 1337,
    group_strategy: str = "stem",
) -> list[ManifestRecord]:
    """Scan class folders and write a grouped, stratified manifest.

    Both ``data_root/<class_name>/**`` and split-first layouts such as
    ``data_root/train/<class_name>/**`` plus ``data_root/test/<class_name>/**``
    are supported. In split-first layouts, existing splits are preserved and
    the training split is divided into train/val when no validation folder is
    provided.

    Args:
        group_strategy: ``"stem"`` (one group per file, safe default) or
            ``"parent"`` (one group per folder — use when each folder holds one
            source scene and its manipulations). For pair-based datasets with
            custom naming, generate the CSV yourself and supply ``group_id``.
    """
    if group_strategy not in {"stem", "parent"}:
        raise ValueError("group_strategy must be 'stem' or 'parent'")
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Invalid val/test fractions")

    root = Path(data_root)
    if not root.is_dir():
        raise ManifestError(f"data_root does not exist: {root}")

    explicit_splits = [
        split for split in VALID_SPLITS
        if (root / split).is_dir()
        and all(_class_directory(root / split, label) is not None for label in class_names)
    ]
    if "train" in explicit_splits and any(
        split in explicit_splits for split in ("val", "test")
    ):
        return _build_split_first_manifest(
            root,
            output_csv,
            class_names,
            explicit_splits,
            val_fraction=val_fraction,
            seed=seed,
            group_strategy=group_strategy,
        )

    records: list[ManifestRecord] = []
    for label in class_names:
        class_dir = _class_directory(root, label)
        if class_dir is None:
            raise ManifestError(
                f"Missing class folder for {label!r} under {root}. Expected one folder per class: "
                f"{', '.join(class_names)}"
            )

        files = sorted(
            file
            for file in class_dir.rglob("*")
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ManifestError(f"No images found under {class_dir}")

        for file in files:
            relative = file.relative_to(root)
            group_id = (
                file.stem
                if group_strategy == "stem"
                else file.parent.relative_to(root).as_posix()
            )
            source_dir = file.parent.relative_to(class_dir).as_posix()
            records.append(
                ManifestRecord(
                    path=relative.as_posix(),
                    label=label,
                    split="train",  # replaced below
                    group_id=group_id,
                    source="" if source_dir == "." else source_dir,
                )
            )

    assigned = _assign_splits_grouped(
        records,
        class_names,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )

    _write_manifest(output_csv, assigned)
    return assigned


def _class_directory(parent: Path, label: str) -> Path | None:
    candidates = (label, *CLASS_FOLDER_ALIASES.get(label, ()))
    existing = {
        child.name: child
        for child in parent.iterdir()
        if child.is_dir()
    }
    return next((existing[name] for name in candidates if name in existing), None)


def _build_split_first_manifest(
    root: Path,
    output_csv: str | Path,
    class_names: Sequence[str],
    explicit_splits: Sequence[str],
    *,
    val_fraction: float,
    seed: int,
    group_strategy: str,
) -> list[ManifestRecord]:
    records_by_split: dict[str, list[ManifestRecord]] = {
        split: [] for split in explicit_splits
    }
    for split in explicit_splits:
        for label in class_names:
            class_dir = _class_directory(root / split, label)
            if class_dir is None:
                raise ManifestError(f"Missing class folder for {label!r} under {root / split}")
            files = sorted(
                file
                for file in class_dir.rglob("*")
                if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not files:
                raise ManifestError(f"No images found under {class_dir}")

            for file in files:
                relative = file.relative_to(root)
                if split == "train":
                    if group_strategy == "stem":
                        group = file.stem
                    elif group_strategy == "parent":
                        group = file.parent.relative_to(root / split).as_posix()
                    else:
                        raise ValueError("group_strategy must be 'stem' or 'parent'")
                    group_id = f"{split}/{label}/{group}"
                else:
                    group_id = relative.with_suffix("").as_posix()
                source_dir = file.parent.relative_to(class_dir).as_posix()
                records_by_split[split].append(
                    ManifestRecord(
                        path=relative.as_posix(),
                        label=label,
                        split=split,
                        group_id=group_id,
                        source="" if source_dir == "." else source_dir,
                    )
                )

    training_records = records_by_split["train"]
    if "val" not in records_by_split and val_fraction > 0:
        assigned_train = _assign_splits_grouped(
            training_records,
            class_names,
            val_fraction=val_fraction,
            test_fraction=0.0,
            seed=seed,
        )
    else:
        assigned_train = training_records

    assigned = [
        *assigned_train,
        *(
            record
            for split in explicit_splits
            if split != "train"
            for record in records_by_split[split]
        ),
    ]
    _write_manifest(output_csv, assigned)
    return assigned


def _write_manifest(output_csv: str | Path, records: Sequence[ManifestRecord]) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS])
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "path": record.path,
                    "label": record.label,
                    "split": record.split,
                    "group_id": record.group_id,
                    "source": record.source,
                }
            )


def _split_sizes(total_groups: int, val_fraction: float, test_fraction: float) -> tuple[int, int, int]:
    """Return (n_train, n_val, n_test) ensuring every non-zero fraction gets data."""
    if total_groups <= 0:
        return 0, 0, 0
    if total_groups == 1:
        return 1, 0, 0

    n_val = round(total_groups * val_fraction)
    n_test = round(total_groups * test_fraction)
    if val_fraction > 0:
        n_val = max(1, n_val)
    if test_fraction > 0:
        n_test = max(1, n_test)

    # Keep at least one group for training.
    while n_val + n_test >= total_groups:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
    return total_groups - n_val - n_test, n_val, n_test


def _assign_splits_grouped(
    records: list[ManifestRecord],
    class_names: Sequence[str],
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> list[ManifestRecord]:
    """Stratify by label and split whole groups, never individual images."""
    rng = random.Random(seed)
    split_by_index: dict[int, str] = {}
    indices_by_label: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        indices_by_label[record.label].append(index)

    for label in class_names:
        groups: dict[str, list[int]] = defaultdict(list)
        for index in indices_by_label[label]:
            groups[records[index].group_id].append(index)

        group_ids = sorted(groups)
        rng.shuffle(group_ids)
        n_train, n_val, n_test = _split_sizes(
            len(group_ids), val_fraction, test_fraction
        )

        for position, group_id in enumerate(group_ids):
            if position < n_train:
                split = "train"
            elif position < n_train + n_val:
                split = "val"
            else:
                split = "test"
            for index in groups[group_id]:
                split_by_index[index] = split

    return [
        ManifestRecord(
            path=record.path,
            label=record.label,
            split=split_by_index[index],
            group_id=record.group_id,
            source=record.source,
        )
        for index, record in enumerate(records)
    ]
