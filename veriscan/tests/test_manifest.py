from pathlib import Path

import pytest
from PIL import Image

from ml.data.manifest import (
    ManifestError,
    ManifestRecord,
    build_manifest,
    dataset_stats,
    find_group_leaks,
    load_manifest,
    records_for_split,
)

LABELS = ["authentic", "ai_generated", "manipulated"]


def _make_dataset(root: Path, per_class: int = 8) -> None:
    for label in LABELS:
        folder = root / label
        folder.mkdir(parents=True)
        for index in range(per_class):
            Image.new("RGB", (16, 16), color=(index * 20, 64, 128)).save(
                folder / f"{label}_{index}.png"
            )


def test_build_and_load_manifest(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _make_dataset(data_root)
    output = tmp_path / "manifest.csv"

    records = build_manifest(
        data_root,
        output,
        LABELS,
        val_fraction=0.2,
        test_fraction=0.2,
        seed=1,
    )
    loaded = load_manifest(output, LABELS)
    stats = dataset_stats(loaded, LABELS)

    assert len(records) == len(loaded) == 24
    assert len(records_for_split(loaded, "train")) == 12
    assert len(records_for_split(loaded, "val")) == 6
    assert len(records_for_split(loaded, "test")) == 6
    assert find_group_leaks(loaded) == {}
    for label in LABELS:
        assert sum(stats[split][label] for split in ("train", "val", "test")) == 8


def test_build_manifest_preserves_split_first_layout(tmp_path: Path) -> None:
    labels = ["FAKE", "REAL"]
    data_root = tmp_path / "cifake"
    for split in ("train", "test"):
        for label in labels:
            folder = data_root / split / label
            folder.mkdir(parents=True)
            for index in range(10):
                Image.new("RGB", (8, 8), color=(index, 64, 128)).save(
                    folder / f"{index}.png"
                )
    output = tmp_path / "manifest.csv"

    records = build_manifest(data_root, output, labels, val_fraction=0.2, seed=1)
    stats = dataset_stats(load_manifest(output, labels), labels)

    assert len(records) == 40
    assert stats == {
        "train": {"FAKE": 8, "REAL": 8},
        "val": {"FAKE": 2, "REAL": 2},
        "test": {"FAKE": 10, "REAL": 10},
    }
    assert find_group_leaks(records) == {}
    assert all(
        record.path.startswith("test/")
        for record in records
        if record.split == "test"
    )


def test_cifake_source_folders_map_to_detector_labels(tmp_path: Path) -> None:
    data_root = tmp_path / "cifake"
    for split in ("train", "test"):
        for folder_name in ("FAKE", "REAL"):
            class_dir = data_root / split / folder_name
            class_dir.mkdir(parents=True)
            for index in range(4):
                Image.new("RGB", (8, 8), color=(index, 64, 128)).save(
                    class_dir / f"{index}.png"
                )
    labels = ["real", "ai_generated"]

    records = build_manifest(data_root, tmp_path / "cifake.csv", labels, val_fraction=0)
    loaded = load_manifest(tmp_path / "cifake.csv", labels)

    assert {record.label for record in loaded} == set(labels)
    assert {
        record.label for record in loaded if "/FAKE/" in f"/{record.path}"
    } == {"ai_generated"}
    assert {
        record.label for record in loaded if "/REAL/" in f"/{record.path}"
    } == {"real"}
    assert len(records) == 16


def test_duplicate_paths_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "dupes.csv"
    manifest.write_text(
        "path,label,split,group_id\n"
        "authentic/a.png,authentic,train,a\n"
        "authentic/a.png,ai_generated,val,b\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(manifest, LABELS)


def test_missing_columns_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "bad.csv"
    manifest.write_text("path,label\na.png,authentic\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="missing column"):
        load_manifest(manifest, LABELS)


def test_group_leaks_detected() -> None:
    records = [
        ManifestRecord("a.png", "authentic", "train", "scene-1"),
        ManifestRecord("b.png", "manipulated", "test", "scene-1"),
    ]
    leaks = find_group_leaks(records)
    assert set(leaks["scene-1"]) == {"train", "test"}
