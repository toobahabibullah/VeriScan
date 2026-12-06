import csv
from pathlib import Path

from PIL import Image

from ml.data.build_casia_manifest import build_casia_manifest
from ml.data.manifest import dataset_stats, find_group_leaks, load_manifest


def test_casia_manifest_skips_bad_images_and_keeps_source_pairs_together(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "CASIA2"
    authentic_dir = data_root / "Au"
    tampered_dir = data_root / "Tp"
    authentic_dir.mkdir(parents=True)
    tampered_dir.mkdir(parents=True)
    groundtruth_dir = data_root / "CASIA 2 Groundtruth"
    groundtruth_dir.mkdir()
    records_per_class = 20

    for index in range(1, records_per_class + 1):
        Image.new("RGB", (16, 16), color=(index, 40, 80)).save(
            authentic_dir / f"Au_ani_{index:05}.jpg"
        )
        extension = ".tif" if index % 2 else ".bmp"
        Image.new("RGB", (16, 16), color=(80, index, 40)).save(
            tampered_dir
            / f"Tp_D_CNN_M_N_ani{index:05}_ani{(index % records_per_class) + 1:05}_{index:05}{extension}"
        )
        Image.new("L", (16, 16), color=0).save(
            groundtruth_dir / f"Tp_sample_{index:05}_gt.png"
        )

    bad_image = tampered_dir / "Tp_D_CNN_M_N_ani00001_ani00002_99999.jpg"
    bad_image.write_bytes(b"not an image")
    output = tmp_path / "casia.csv"

    records = build_casia_manifest(
        data_root,
        output,
        seed=7,
        val_fraction=0.2,
        test_fraction=0.2,
    )
    repeated = build_casia_manifest(
        data_root,
        tmp_path / "casia_repeat.csv",
        seed=7,
        val_fraction=0.2,
        test_fraction=0.2,
    )
    loaded = load_manifest(output, ("authentic", "manipulated"))
    stats = dataset_stats(loaded, ("authentic", "manipulated"))

    assert len(records) == len(loaded) == records_per_class * 2
    assert stats == {
        "train": {"authentic": 12, "manipulated": 12},
        "val": {"authentic": 4, "manipulated": 4},
        "test": {"authentic": 4, "manipulated": 4},
    }
    assert find_group_leaks(loaded) == {}
    assert [(record.path, record.split) for record in records] == [
        (record.path, record.split) for record in repeated
    ]
    with output.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {"path", "label", "format", "split", "group_id"} == set(rows[0])
    assert {row["format"] for row in rows} == {"jpg", "tif", "bmp"}
    assert {row["label"] for row in rows} == {"authentic", "manipulated"}
    for index in range(1, records_per_class + 1):
        source_id = f"source:ani{index:05}"
        source_rows = [row for row in rows if row["group_id"] == source_id]
        assert {row["label"] for row in source_rows} == {"authentic", "manipulated"}
        assert len({row["split"] for row in source_rows}) == 1
