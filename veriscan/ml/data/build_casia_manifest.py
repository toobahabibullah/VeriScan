"""Build a readable, grouped train/val/test manifest for CASIA 2.0."""

from __future__ import annotations

import argparse
import csv
import logging
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from ml.config import ConfigError, load_config
from ml.data.manifest import (
    IMAGE_EXTENSIONS,
    count_missing_files,
    dataset_stats,
    find_group_leaks,
    load_manifest,
)

LOGGER = logging.getLogger("veriscan.casia_manifest")
AUTHENTIC_SOURCE_PATTERN = re.compile(r"^Au_([A-Za-z]{3})_(\d{5})$", re.IGNORECASE)
SOURCE_TOKEN_PATTERN = re.compile(r"(?<![a-z0-9])([a-z]{3}\d{5})(?!\d)", re.IGNORECASE)
SPLIT_FOLDS = 20
CASIA_CLASS_NAMES = ("authentic", "manipulated")


@dataclass(frozen=True)
class CasiaRecord:
    path: str
    label: int
    image_format: str
    split: str
    group_id: str


def build_casia_manifest(
    data_root: str | Path,
    output_csv: str | Path,
    *,
    seed: int = 1337,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    authentic_dir: str = "Au",
    tampered_dir: str = "Tp",
) -> list[CasiaRecord]:
    """Scan Au/Tp, skip unreadable images, group source/forgery pairs, then split."""
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Invalid val/test fractions")

    root = Path(data_root)
    authentic_root = root / authentic_dir
    tampered_root = root / tampered_dir
    for folder in (authentic_root, tampered_root):
        if not folder.is_dir():
            raise FileNotFoundError(f"CASIA class folder not found: {folder}")

    authentic_files = _image_files(authentic_root)
    tampered_files = _image_files(tampered_root)
    LOGGER.info(
        "Discovered %d authentic and %d tampered image candidates",
        len(authentic_files),
        len(tampered_files),
    )

    source_ids: dict[Path, str] = {}
    source_to_authentic: dict[str, Path] = {}
    for path in authentic_files:
        match = AUTHENTIC_SOURCE_PATTERN.fullmatch(path.stem)
        if match:
            source_id = f"{match.group(1)}{match.group(2)}".lower()
            source_ids[path] = source_id
            source_to_authentic.setdefault(source_id, path)

    authentic_group = {
        path: f"source:{source_ids.get(path, path.stem.lower())}"
        for path in authentic_files
    }
    tampered_group: dict[Path, str] = {}
    unmatched_sources: list[Path] = []
    for path in tampered_files:
        matched_ids = [
            token.lower()
            for token in SOURCE_TOKEN_PATTERN.findall(path.stem)
            if token.lower() in source_to_authentic
        ]
        if matched_ids:
            tampered_group[path] = f"source:{matched_ids[0]}"
        else:
            tampered_group[path] = f"unlinked:{path.stem.lower()}"
            unmatched_sources.append(path)
    if unmatched_sources:
        LOGGER.warning(
            "%d tampered filename(s) had no matching Au source token; "
            "they will be isolated as individual groups (e.g. %s)",
            len(unmatched_sources),
            unmatched_sources[:5],
        )

    records: list[CasiaRecord] = []
    unreadable: list[tuple[Path, str]] = []
    for label, files, groups in (
        (0, authentic_files, authentic_group),
        (1, tampered_files, tampered_group),
    ):
        for path in files:
            try:
                with Image.open(path) as image:
                    image.load()
            except (
                EOFError,
                Image.DecompressionBombError,
                OSError,
                SyntaxError,
                ValueError,
            ) as exc:
                unreadable.append((path, str(exc)))
                continue
            records.append(
                CasiaRecord(
                    path=path.relative_to(root).as_posix(),
                    label=label,
                    image_format=path.suffix.lower().lstrip("."),
                    split="",
                    group_id=groups[path],
                )
            )

    LOGGER.info("Unreadable images skipped: %d", len(unreadable))
    if unreadable:
        LOGGER.warning(
            "Skipped %d unreadable image(s): %s",
            len(unreadable),
            [(path.relative_to(root).as_posix(), error) for path, error in unreadable[:5]],
        )
    if not records or {record.label for record in records} != {0, 1}:
        raise ValueError("CASIA scan must produce readable authentic and tampered images")

    assigned = _assign_grouped_splits(
        records,
        seed=seed,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )
    _write_manifest(output_csv, assigned)
    return assigned


def _image_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _assign_grouped_splits(
    records: Sequence[CasiaRecord],
    *,
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> list[CasiaRecord]:
    groups = np.asarray([record.group_id for record in records])
    labels = np.asarray([record.label for record in records])
    group_count = len(set(groups))
    fold_count = min(SPLIT_FOLDS, group_count)
    if fold_count < 3:
        raise ValueError("Need at least three source groups to create train/val/test splits")

    test_fold_count = round(test_fraction * fold_count)
    val_fold_count = round(val_fraction * fold_count)
    if test_fraction > 0:
        test_fold_count = max(1, test_fold_count)
    if val_fraction > 0:
        val_fold_count = max(1, val_fold_count)
    if test_fold_count + val_fold_count >= fold_count:
        raise ValueError("val/test fractions leave no fold for training")

    fold_by_record = np.full(len(records), -1, dtype=np.int32)
    splitter = StratifiedGroupKFold(
        n_splits=fold_count,
        shuffle=True,
        random_state=seed,
    )
    for fold, (_, test_indices) in enumerate(
        splitter.split(np.zeros(len(records)), labels, groups)
    ):
        fold_by_record[test_indices] = fold
    if np.any(fold_by_record < 0):
        raise RuntimeError("Stratified group split did not assign every CASIA record")

    fold_order = list(range(fold_count))
    random.Random(seed + 1).shuffle(fold_order)
    test_folds = set(fold_order[:test_fold_count])
    val_folds = set(fold_order[test_fold_count : test_fold_count + val_fold_count])

    assigned: list[CasiaRecord] = []
    for index, record in enumerate(records):
        fold = int(fold_by_record[index])
        split = "test" if fold in test_folds else "val" if fold in val_folds else "train"
        assigned.append(
            CasiaRecord(
                path=record.path,
                label=record.label,
                image_format=record.image_format,
                split=split,
                group_id=record.group_id,
            )
        )
    return assigned


def _write_manifest(path: str | Path, records: Sequence[CasiaRecord]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("path", "label", "format", "split", "group_id"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "path": record.path,
                    "label": CASIA_CLASS_NAMES[record.label],
                    "format": record.image_format,
                    "split": record.split,
                    "group_id": record.group_id,
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a grouped CASIA 2.0 manifest.")
    parser.add_argument("--config", required=True, help="CASIA experiment YAML config.")
    parser.add_argument("--data-root", help="Override paths.data_root.")
    parser.add_argument("--out", help="Override paths.manifest.")
    parser.add_argument("--seed", type=int, help="Override the config seed.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    overrides = []
    if args.data_root:
        overrides.append(f"paths.data_root={args.data_root}")
    if args.out:
        overrides.append(f"paths.manifest={args.out}")
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    try:
        cfg = load_config(args.config, overrides=overrides)
    except ConfigError as exc:
        raise SystemExit(f"Config error: {exc}") from exc

    if cfg.data.class_names != CASIA_CLASS_NAMES:
        raise SystemExit(
            "CASIA config data.class_names must be ['authentic', 'manipulated']"
        )

    paths = cfg.resolve_paths()
    LOGGER.info(    "Scanning %s (authentic/manipulated)", paths.data_root)
    LOGGER.info(
        "Grouping each Au image with Tp images whose first encoded source ID matches it."
    )
    try:
        build_casia_manifest(
            paths.data_root,
            paths.manifest,
            seed=cfg.seed,
            val_fraction=cfg.data.val_fraction,
            test_fraction=cfg.data.test_fraction,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"CASIA manifest build failed: {exc}") from exc

    records = load_manifest(paths.manifest, cfg.data.class_names)
    stats = dataset_stats(records, cfg.data.class_names)
    LOGGER.info("Wrote %s (%d readable images)", paths.manifest, len(records))
    for split in ("train", "val", "test"):
        counts = stats[split]
        LOGGER.info(
            "  %-5s %5d  (authentic=%d, manipulated=%d)",
            split,
            sum(counts.values()),
            counts["authentic"],
            counts["manipulated"],
        )

    with paths.manifest.open("r", encoding="utf-8", newline="") as stream:
        format_counts = Counter(row["format"] for row in csv.DictReader(stream))
    LOGGER.info("Formats: %s", dict(sorted(format_counts.items())))
    leaks = find_group_leaks(records)
    if leaks:
        raise SystemExit(f"CASIA split leakage detected across {len(leaks)} groups")
    LOGGER.info("No source groups span multiple splits.")

    missing = count_missing_files(records, paths.data_root)
    if missing:
        raise SystemExit(f"{len(missing)} manifest paths are missing: {missing[:5]}")
    LOGGER.info("All manifest paths exist.")


if __name__ == "__main__":
    main()
